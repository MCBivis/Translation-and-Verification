from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import sys
from pathlib import Path
from typing import Any

import funny_parser as ast
from funny_lexer import TOKEN_SPECS, build_lexer
from funny_semantic import SemanticAnalyzer
from funny_ir_opt import IRGenerator, build_cfg, optimize_cfg, Instruction, BasicBlock


class CompileError(Exception):
    pass


class RuntimeExecutionError(Exception):
    pass


def parse_program(source: str):
    _, _, lexer = build_lexer(TOKEN_SPECS)
    return ast.Parser(lexer.tokenize(source)).parse()


def java_name(name: str) -> str:
    if name.startswith("%t"):
        name = "$t" + name[2:]
    if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", name):
        raise CompileError(f"Имя '{name}' нельзя представить как имя Java/JVM")
    return name


def jtype(t: str) -> str:
    if t == "int": return "int"
    if t == "int[]": return "ImmutableIntArray"
    raise CompileError(f"Неподдерживаемый тип JVM: {t}")


def literal(value: Any) -> str:
    if isinstance(value, bool): return "true" if value else "false"
    if isinstance(value, int): return str(value)
    if isinstance(value, str): return java_name(value)
    raise CompileError(f"Неподдерживаемый операнд: {value!r}")


def compile_function(fn: dict[str, Any], source_fn: Any, semantic: dict[str, Any], signatures: dict[str, Any], class_name: str) -> str:
    params = source_fn.parameters
    returns = source_fn.returns
    param_types = [SemanticAnalyzer.type_name(x.type) for x in params]
    return_types = [SemanticAnalyzer.type_name(x.type) for x in returns]
    if len(return_types) > 1 and any(t != "int" for t in return_types):
        raise CompileError(f"Функция {fn['name']}: множественный возврат через int[] поддерживает только int")

    # All user-visible variables and inferred locals.
    types: dict[str, str] = {}
    for v in params + returns:
        types[v.name] = SemanticAnalyzer.type_name(v.type)
    for v in getattr(source_fn, "uses", []):
        if v.type is not None:
            types[v.name] = SemanticAnalyzer.type_name(v.type)
    for item in semantic.get("inferred_locals", []):
        if item.get("type") in ("int", "int[]"):
            types[item["name"]] = item["type"]

    blocks = build_cfg(fn)
    # Infer the types of temporaries and any IR-created destinations.
    for _ in range(4):
        for block in blocks:
            for ins in block.instructions:
                dsts = ins.dst if isinstance(ins.dst, list) else ([ins.dst] if ins.dst else [])
                inferred = None
                if ins.op in {"add", "sub", "mul", "div", "neg", "load", "length"}: inferred = "int"
                elif ins.op in {"eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not", "implies"}: inferred = "bool"
                elif ins.op == "const": inferred = "bool" if ins.args and isinstance(ins.args[0], bool) else "int"
                elif ins.op == "call" and ins.args:
                    callee = signatures.get(ins.args[0], {})
                    rts = callee.get("returns", [])
                    if rts: inferred = rts[0]
                elif ins.op == "mov" and ins.args:
                    x = ins.args[0]
                    if isinstance(x, str): inferred = types.get(x)
                    elif isinstance(x, bool): inferred = "bool"
                    elif isinstance(x, int): inferred = "int"
                elif ins.op == "call_multi" and ins.args:
                    rts = signatures.get(ins.args[0], {}).get("returns", [])
                    for d, t in zip(dsts, rts): types.setdefault(d, t)
                if inferred:
                    for d in dsts: types.setdefault(d, inferred)
        # propagate simple moves once source type becomes known

    # Any array used by load/store must have the runtime type.
    for block in blocks:
        for ins in block.instructions:
            if ins.op in ("load", "store") and ins.args and isinstance(ins.args[0], str):
                types[ins.args[0]] = "int[]"

    # Catch unresolved variable declarations rather than generating invalid Java.
    all_names = set(types)
    for block in blocks:
        for ins in block.instructions:
            if isinstance(ins.dst, str): all_names.add(ins.dst)
            elif isinstance(ins.dst, list): all_names.update(ins.dst)
    for name in all_names:
        if name.startswith("%t") and name not in types:
            types[name] = "int"
        elif name not in types:
            types[name] = "int"

    if len(return_types) == 1:
        method_return = jtype(return_types[0])
    else:
        method_return = "int[]"
    signature = ", ".join(f"{jtype(t)} {java_name(p.name)}" for p, t in zip(params, param_types))
    lines = [f"  public static {method_return} {java_name(fn['name'])}({signature}) {{"]
    declared = set()
    for name, t in sorted(types.items()):
        if name in {p.name for p in params}: continue
        if name in declared: continue
        jt = "boolean" if t == "bool" else jtype(t)
        lines.append(f"    {jt} {java_name(name)}" + (" = false;" if jt == "boolean" else " = 0;" if jt == "int" else " = null;") )
        declared.add(name)

    # JVM-style control flow using a program counter and switch over basic blocks.
    block_ids = {b.name: i for i, b in enumerate(blocks)}
    lines.append("    int __pc = 0;")
    lines.append("    while (true) {")
    lines.append("      switch (__pc) {")
    tuple_counter = 0
    for index, block in enumerate(blocks):
        lines.append(f"        case {index}: {{ // {block.name}")
        terminated = False
        for ins in block.instructions:
            op, a, dst = ins.op, ins.args or [], ins.dst
            if op == "nop": continue
            if op == "const":
                lines.append(f"          {java_name(dst)} = {literal(a[0])};")
            elif op == "mov":
                lines.append(f"          {java_name(dst)} = {literal(a[0])};")
            elif op in {"add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "implies"}:
                symbols = {"add":"+", "sub":"-", "mul":"*", "div":"/", "eq":"==", "ne":"!=", "lt":"<", "le":"<=", "gt":">", "ge":">=", "and":"&&", "or":"||", "implies":"||"}
                left, right = literal(a[0]), literal(a[1])
                expr = f"(!({left}) || ({right}))" if op == "implies" else f"({left} {symbols[op]} {right})"
                lines.append(f"          {java_name(dst)} = {expr};")
            elif op == "neg": lines.append(f"          {java_name(dst)} = -({literal(a[0])});")
            elif op == "not": lines.append(f"          {java_name(dst)} = !({literal(a[0])});")
            elif op == "length": lines.append(f"          {java_name(dst)} = {literal(a[0])}.length();")
            elif op == "load": lines.append(f"          {java_name(dst)} = {literal(a[0])}.get({literal(a[1])});")
            elif op == "store":
                arr = java_name(a[0]); lines.append(f"          {arr} = {arr}.with({literal(a[1])}, {literal(a[2])});")
            elif op == "call":
                callee = java_name(a[0]); args = ", ".join(literal(x) for x in a[1:])
                lines.append(f"          {java_name(dst)} = {callee}({args});")
            elif op == "call_multi":
                callee = java_name(a[0]); args = ", ".join(literal(x) for x in a[1:])
                tmp = f"__tuple_{tuple_counter}"; tuple_counter += 1
                lines.append(f"          int[] {tmp} = {callee}({args});")
                for i, target in enumerate(dst): lines.append(f"          {java_name(target)} = {tmp}[{i}];")
            elif op == "jmp":
                lines.append(f"          __pc = {block_ids[a[0]]}; continue;"); terminated = True
            elif op == "br":
                yes, no = block_ids[a[1]], block_ids[a[2]]
                lines.append(f"          __pc = {literal(a[0])} ? {yes} : {no}; continue;"); terminated = True
            elif op == "return":
                if len(a) == 0: lines.append("          return;")
                elif len(a) == 1: lines.append(f"          return {literal(a[0])};")
                else: lines.append("          return new int[]{" + ", ".join(literal(x) for x in a) + "};")
                terminated = True
            elif op in ("assert", "assume"):
                # Contracts are deliberately omitted: runtime contracts/VC are bonus features.
                pass
            else:
                raise CompileError(f"Не поддерживается IR-операция '{op}' в функции {fn['name']}")
        if not terminated:
            if index + 1 < len(blocks):
                lines.append(f"          __pc = {index + 1}; continue;")
            else:
                if len(return_types) == 1: lines.append(f"          return {java_name(returns[0].name)};")
                else: lines.append("          return new int[]{" + ", ".join(java_name(x.name) for x in returns) + "};")
        lines.append("        }")
    lines += ["        default: throw new IllegalStateException(\"invalid CFG program counter: \" + __pc);", "      }", "    }", "  }"]
    return "\n".join(lines)


def generate_java(program: Any, semantic: dict[str, Any], ir: dict[str, Any], class_name: str) -> str:
    class_name = java_name(class_name)
    signatures = semantic["function_signatures"]
    functions = {f.name: f for f in program.functions}
    chunks = ["import java.util.Arrays;", "", f"public final class {class_name} {{", f"  private {class_name}() {{}}"]
    for fn_ir in ir["functions"]:
        chunks.append(compile_function(fn_ir, functions[fn_ir["name"]], semantic, signatures, class_name))
    # Java launcher is separate from the Funny ABI method main().
    main_fn = functions.get("main")
    if main_fn is not None and (not main_fn.parameters or
            (len(main_fn.parameters) == 1 and SemanticAnalyzer.type_name(main_fn.parameters[0].type) in ("int", "int[]"))):
        rt = [SemanticAnalyzer.type_name(v.type) for v in main_fn.returns]
        chunks.append("  public static void main(String[] args) {")
        if len(main_fn.parameters) == 1:
            pt = SemanticAnalyzer.type_name(main_fn.parameters[0].type)
            if pt == "int":
                chunks.append("    int __arg0 = args.length == 0 ? 0 : Integer.parseInt(args[0]);")
                call = "main(__arg0)"
            else:
                chunks.append("    int[] __values = args.length == 0 || args[0].isEmpty() ? new int[0] : Arrays.stream(args[0].split(\",\")).mapToInt(Integer::parseInt).toArray();")
                chunks.append("    ImmutableIntArray __arg0 = ImmutableIntArray.copyOf(__values);")
                call = "main(__arg0)"
        else:
            call = "main()"
        if len(rt) == 1 and rt[0] == "int": chunks.append(f"    System.out.println({call});")
        elif len(rt) == 1: chunks.append(f"    System.out.println({call});")
        else: chunks.append(f"    System.out.println(Arrays.toString({call}));")
        chunks.append("  }")
    chunks.append("}")
    return "\n\n".join(chunks) + "\n"


def _type_of_var(v: Any) -> str:
    return SemanticAnalyzer.type_name(v.type)


def _build_asm_payload(program: Any, semantic: dict[str, Any], ir: dict[str, Any]) -> dict[str, Any]:
    source_functions = {f.name: f for f in program.functions}
    signatures: dict[str, Any] = {}
    for fn in program.functions:
        signatures[fn.name] = {
            "name": fn.name,
            "params": [_type_of_var(v) for v in fn.parameters],
            "returns": [_type_of_var(v) for v in fn.returns],
        }

    payload_functions = []
    for fn_ir in ir["functions"]:
        source_fn = source_functions[fn_ir["name"]]
        types: dict[str, str] = {}
        for v in list(source_fn.parameters) + list(source_fn.returns):
            types[v.name] = _type_of_var(v)
        for v in getattr(source_fn, "uses", []):
            if v.type is not None:
                types[v.name] = _type_of_var(v)
        for item in semantic.get("inferred_locals", []):
            if item.get("type") in ("int", "int[]"):
                types[item["name"]] = item["type"]

        blocks = build_cfg(fn_ir)
        for _ in range(8):
            changed = False
            for block in blocks:
                for ins in block.instructions:
                    dsts = ins.dst if isinstance(ins.dst, list) else ([ins.dst] if ins.dst else [])
                    inferred = None
                    if ins.op in {"add", "sub", "mul", "div", "neg", "load", "length"}: inferred = "int"
                    elif ins.op in {"eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not", "implies"}: inferred = "bool"
                    elif ins.op == "const" and ins.args: inferred = "bool" if isinstance(ins.args[0], bool) else "int"
                    elif ins.op in {"call", "call_multi"} and ins.args:
                        callee = signatures.get(ins.args[0], {})
                        rts = callee.get("returns", [])
                        if ins.op == "call" and rts: inferred = rts[0]
                        elif ins.op == "call_multi":
                            for d, t in zip(dsts, rts):
                                if d not in types: types[d] = t; changed = True
                    elif ins.op == "mov" and ins.args:
                        x = ins.args[0]
                        inferred = types.get(x) if isinstance(x, str) else ("bool" if isinstance(x, bool) else "int" if isinstance(x, int) else None)
                    if inferred:
                        for d in dsts:
                            if d not in types: types[d] = inferred; changed = True
                    if ins.op in ("load", "store") and ins.args and isinstance(ins.args[0], str):
                        if types.get(ins.args[0]) != "int[]": types[ins.args[0]] = "int[]"; changed = True
            if not changed: break

        all_names = set(types)
        for block in blocks:
            for ins in block.instructions:
                if isinstance(ins.dst, str): all_names.add(ins.dst)
                elif isinstance(ins.dst, list): all_names.update(ins.dst)
        for name in all_names:
            types.setdefault(name, "int")
        # Return variables and all temporaries receive JVM local slots.
        locals_map = {name: types[name] for name in sorted(all_names)
                      if name not in {v.name for v in source_fn.parameters}}
        block_data = []
        for block in blocks:
            block_data.append({
                "name": block.name,
                "instructions": [ins.to_dict() for ins in block.instructions],
            })
        payload_functions.append({
            "name": fn_ir["name"],
            "params": [{"name": v.name, "type": _type_of_var(v)} for v in source_fn.parameters],
            "returns": [{"name": v.name, "type": _type_of_var(v)} for v in source_fn.returns],
            "locals": locals_map,
            "blocks": block_data,
        })

    main_fn = source_functions.get("main")
    main_info = None if main_fn is None else {
        "params": [{"name": v.name, "type": _type_of_var(v)} for v in main_fn.parameters],
        "returns": [{"name": v.name, "type": _type_of_var(v)} for v in main_fn.returns],
    }
    return {
        "signatures": [{"name": name, "params": sig["params"], "returns": sig["returns"]}
                       for name, sig in signatures.items()],
        "functions": payload_functions,
        **({"main": main_info} if main_info is not None else {}),
    }


def _build_asm_backend(project_dir: Path) -> Path:
    import os
    import shutil
    pom = project_dir / "asm-backend" / "pom.xml"
    jar = project_dir / "asm-backend" / "target" / "funny-asm-backend-1.0.0.jar"
    if not pom.exists():
        raise CompileError("Не найден asm-backend/pom.xml")
    if not jar.exists():
        maven = shutil.which("mvn.cmd") or shutil.which("mvn")
        if not maven:
            raise CompileError(
                "Maven не найден. Проверьте переменную PATH."
            )
        try:
            result = subprocess.run(
                [maven, "-q", "-f", str(pom), "package"],
                cwd=str(project_dir),
                text=True,
                capture_output=True,
                shell=(os.name == "nt")
            )
        except OSError as exc:
            raise CompileError(
                f"Не удалось запустить Maven: {exc}"
            ) from exc
        if result.returncode:
            raise CompileError(
                "Не удалось собрать ASM-backend через Maven.\n"
                + result.stdout + "\n" + result.stderr
            )
    if not jar.exists():
        raise CompileError(
            "Maven завершился, но ASM-backend JAR не найден: " + str(jar)
        )
    return jar


def compile_file(source_path: Path, output_dir: Path, class_name: str | None = None, run: bool = False, program_args: list[str] | None = None) -> dict[str, Any]:
    source = source_path.read_text(encoding="utf-8")
    program = parse_program(source)
    semantic = SemanticAnalyzer().analyze(program)
    if semantic["status"] != "PASS":
        raise CompileError("Семантические ошибки:\n" + "\n".join(f"- {e['code']}: {e['message']}" for e in semantic["errors"]))

    ir = IRGenerator().generate(program)
    optimized = json.loads(json.dumps(ir))
    for fn in optimized["functions"]:
        fn["instructions"] = [ins for ins in fn["instructions"] if ins["op"] not in ("assert", "assume")]
    optimization_stats = {}
    for fn in optimized["functions"]:
        blocks = build_cfg(fn)
        optimization_stats[fn["name"]] = optimize_cfg(blocks, const_prop=True, algebra=True, dce=True, cse=False)
        fn["instructions"] = [i.to_dict() for b in blocks for i in b.instructions]

    cname = java_name(class_name or re.sub(r"\W", "_", source_path.stem))
    output_dir.mkdir(parents=True, exist_ok=True)
    project_dir = Path(__file__).resolve().parent
    runtime_path = project_dir / "runtime" / "ImmutableIntArray.java"
    if not runtime_path.exists():
        raise CompileError("Не найден runtime/ImmutableIntArray.java")
    runtime_class = output_dir / "funny" / "runtime" / "ImmutableIntArray.class"
    runtime_class.parent.mkdir(parents=True, exist_ok=True)
    runtime_java = output_dir / "ImmutableIntArray.java"
    runtime_java.write_text(runtime_path.read_text(encoding="utf-8"), encoding="utf-8")
    runtime_result = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(output_dir), str(runtime_java)], text=True, capture_output=True)
    if runtime_result.returncode:
        raise CompileError("Не удалось скомпилировать runtime ImmutableIntArray:\n" + runtime_result.stderr)

    payload = _build_asm_payload(program, semantic, optimized)
    with tempfile.TemporaryDirectory(prefix="funny-asm-") as temp_dir:
        json_path = Path(temp_dir) / "program.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        jar = _build_asm_backend(project_dir)
        class_path = output_dir / f"{cname}.class"
        emitted = subprocess.run(["java", "-jar", str(jar), str(json_path), str(class_path), cname], text=True, capture_output=True)
        if emitted.returncode:
            raise CompileError("ASM не смог сгенерировать JVM-класс:\n" + emitted.stderr)

    report = {"status": "PASS", "class": str(class_path), "backend": "ASM 9.7.1 (direct TAC/CFG -> JVM bytecode)", "optimization_stats": optimization_stats}
    if run:
        executed = subprocess.run(["java", "-cp", str(output_dir), cname] + (program_args or []), text=True, capture_output=True)
        report["run_exit_code"] = executed.returncode
        report["stdout"] = executed.stdout
        report["stderr"] = executed.stderr
        if executed.returncode:
            raise RuntimeExecutionError("Запуск JVM завершился с ошибкой:\n" + executed.stderr)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Funny → JVM .class compiler using direct ASM bytecode emission")
    ap.add_argument("source", help="исходный файл .funny")
    ap.add_argument("-d", "--out-dir", default="build", help="каталог выходных файлов")
    ap.add_argument("--class-name", help="имя генерируемого JVM-класса")
    ap.add_argument("--run", action="store_true", help="запустить полученный класс")
    ap.add_argument("--args", nargs="*", default=[], help="аргументы Funny main; для массива используйте один аргумент, например 4,5,6")
    ap.add_argument("--report", default=None, help="путь к JSON-отчёту")
    args = ap.parse_args()
    try:
        result = compile_file(Path(args.source), Path(args.out_dir), args.class_name, args.run, args.args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.report: Path(args.report).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except RuntimeExecutionError as exc:
        print(f"JVM RUNTIME ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"COMPILATION ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
