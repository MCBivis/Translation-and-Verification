from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
COMPILER = ROOT / "funny_jvm.py"
TESTS = ROOT / "tests"


def compile_and_run(name, expected, args=None):
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, str(COMPILER), str(TESTS / f"{name}.funny"), "-d", td, "--run"]
        if args:
            cmd += ["--args", *args]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode != 0:
            raise AssertionError(f"{name}: compiler/run failed\n{result.stdout}\n{result.stderr}")
        if expected not in result.stdout:
            raise AssertionError(f"{name}: expected {expected!r}, got\n{result.stdout}")


def main():
    checks = [
        ("arithmetic", "60"),
        ("if_while", "1"),
        ("multi_return", "9"),
        ("recursion", "120"),
        ("contracts", "7"),
        ("array_update", "[5, 42]", ["5,6"]),
        ("array_copy", "[5, 9]", ["5,6"]),
        # Multi-argument Funny main and predicate-formula declarations.
        ("reverse", "[3, 2, 1]", ["1,2,3", "3"]),
        ("sqrt", "3", ["10"]),
    ]
    passed = 0
    for item in checks:
        name, expected, *rest = item
        args = rest[0] if rest else None
        compile_and_run(name, expected, args)
        passed += 1
        print(f"[PASS] {name}")

    # Negative semantic test: a parameter array is read-only.
    with tempfile.TemporaryDirectory() as td:
        result = subprocess.run([sys.executable, str(COMPILER), str(TESTS / "parameter_write_error.funny"), "-d", td], text=True, capture_output=True)
        assert result.returncode != 0 and "ASSIGN_TO_PARAMETER" in result.stderr
        passed += 1
        print("[PASS] parameter_write_error")

    # Invalid tuple arity is rejected by semantic analysis.
    with tempfile.TemporaryDirectory() as td:
        result = subprocess.run([sys.executable, str(COMPILER), str(TESTS / "tuple_mismatch.funny"), "-d", td], text=True, capture_output=True)
        assert result.returncode != 0 and "RETURN_COUNT_MISMATCH" in result.stderr
        passed += 1
        print("[PASS] tuple_mismatch")

    # JVM exceptions are deliberately not translated: they remain JVM exceptions.
    for name, args, marker in [
        ("division_by_zero", None, "ArithmeticException"),
        ("out_of_bounds", ["1,2"], "ArrayIndexOutOfBoundsException"),
    ]:
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, str(COMPILER), str(TESTS / f"{name}.funny"), "-d", td, "--run"]
            if args: cmd += ["--args", *args]
            result = subprocess.run(cmd, text=True, capture_output=True)
            assert result.returncode != 0 and marker in result.stderr
            passed += 1
            print(f"[PASS] {name} -> {marker}")

    print(f"\nJVM project tests: {passed}/{passed} PASS")


if __name__ == "__main__":
    main()
