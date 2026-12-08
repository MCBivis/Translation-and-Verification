package funny.backend;

import com.google.gson.*;
import org.objectweb.asm.*;
import java.nio.file.*;
import java.util.*;
import static org.objectweb.asm.Opcodes.*;

/** Emits JVM class files directly from optimized Funny three-address IR. */
public final class AsmEmitter {
  static final String ARRAY="funny/runtime/ImmutableIntArray";
  static final Gson G=new Gson();
  static JsonObject root; static String owner; static ClassWriter cw;
  static Map<String,JsonObject> signatures=new LinkedHashMap<>();
  static Map<String,String> types; static Map<String,Integer> slots; static Map<String,Label> labels;
  static MethodVisitor mv; static int nextSlot;
  static String norm(String t){return t.equals("int[]")?ARRAY:t;}
  static String desc(String t){return t.equals("int[]")?"L"+ARRAY+";":t.equals("bool")?"Z":"I";}
  static String typeOf(JsonElement e){return e.isJsonObject()?e.getAsJsonObject().get("type").getAsString():e.getAsString();}
  static String methodDesc(JsonArray ps, JsonArray rs){StringBuilder b=new StringBuilder("("); for(JsonElement p:ps)b.append(desc(typeOf(p))); b.append(')'); if(rs.size()==0)return b+"V"; if(rs.size()==1)return b+desc(typeOf(rs.get(0))); return b+"[I";}
  static int loadOp(String t){return t.equals("int[]")?ALOAD:ILOAD;} static int storeOp(String t){return t.equals("int[]")?ASTORE:ISTORE;}
  static void push(Object x){ if(x instanceof Boolean b)mv.visitInsn(b?ICONST_1:ICONST_0); else if(x instanceof Number n)mv.visitLdcInsn(n.intValue()); else if(x instanceof String s){Integer slot=slots.get(s); if(slot==null)throw new IllegalArgumentException("Unknown IR variable: "+s); String t=types.getOrDefault(s,"int"); mv.visitVarInsn(loadOp(t),slot);} else throw new IllegalArgumentException("Bad operand "+x); }
  static String operandType(Object x){if(x instanceof Boolean)return "bool";if(x instanceof Number)return "int";return types.getOrDefault((String)x,"int");}
  static void store(String name){mv.visitVarInsn(storeOp(types.getOrDefault(name,"int")),slots.get(name));}
  static void emitFunction(JsonObject f){
    String name=f.get("name").getAsString(); JsonArray ps=f.getAsJsonArray("params"), rs=f.getAsJsonArray("returns");
    String md=methodDesc(ps,rs); mv=cw.visitMethod(ACC_PUBLIC|ACC_STATIC,name,md,null,null); mv.visitCode();
    types=new LinkedHashMap<>(); slots=new LinkedHashMap<>(); nextSlot=0;
    for(JsonElement p:ps){JsonObject x=p.getAsJsonObject();String n=x.get("name").getAsString(),t=x.get("type").getAsString();types.put(n,t);slots.put(n,nextSlot++);}
    JsonObject locals=f.getAsJsonObject("locals"); for(String n:locals.keySet()){String t=locals.get(n).getAsString();types.put(n,t);slots.put(n,nextSlot++);}
    JsonArray blocks=f.getAsJsonArray("blocks"); labels=new LinkedHashMap<>(); for(JsonElement e:blocks){JsonObject b=e.getAsJsonObject();labels.put(b.get("name").getAsString(),new Label());}
    for(int blockIndex=0;blockIndex<blocks.size();blockIndex++){JsonElement be=blocks.get(blockIndex);JsonObject b=be.getAsJsonObject();mv.visitLabel(labels.get(b.get("name").getAsString()));JsonArray ins=b.getAsJsonArray("instructions");boolean term=false;
      for(JsonElement ie:ins){JsonObject i=ie.getAsJsonObject();String op=i.get("op").getAsString();JsonArray a=i.has("args")?i.getAsJsonArray("args"):new JsonArray();String dst=i.has("dst")&&!i.get("dst").isJsonNull()&&i.get("dst").isJsonPrimitive()?i.get("dst").getAsString():null;
        switch(op){case "nop":break;
          case "const":case "mov":push(a.get(0).getAsJsonPrimitive().isBoolean()?a.get(0).getAsBoolean():a.get(0).getAsJsonPrimitive().isNumber()?a.get(0).getAsInt():a.get(0).getAsString());store(dst);break;
          case "add":case "sub":case "mul":case "div":case "eq":case "ne":case "lt":case "le":case "gt":case "ge":case "and":case "or":case "implies":{
            Object x=val(a.get(0)),y=val(a.get(1));push(x); if(op.equals("implies")){Label yes=new Label(),end=new Label();mv.visitJumpInsn(IFEQ,yes);push(y);mv.visitJumpInsn(GOTO,end);mv.visitLabel(yes);mv.visitInsn(ICONST_1);mv.visitLabel(end);}else{push(y);int insn=switch(op){case "add"->IADD;case "sub"->ISUB;case "mul"->IMUL;case "div"->IDIV;case "and"->IAND;case "or"->IOR;case "eq"->IF_ICMPEQ;case "ne"->IF_ICMPNE;case "lt"->IF_ICMPLT;case "le"->IF_ICMPLE;case "gt"->IF_ICMPGT;default->IF_ICMPGE;};if(op.length()<=2&&Set.of("eq","ne","lt","le","gt","ge").contains(op)){Label yes=new Label(),end=new Label();mv.visitJumpInsn(insn,yes);mv.visitInsn(ICONST_0);mv.visitJumpInsn(GOTO,end);mv.visitLabel(yes);mv.visitInsn(ICONST_1);mv.visitLabel(end);}else mv.visitInsn(insn);}store(dst);break;}
          case "neg":push(val(a.get(0)));mv.visitInsn(INEG);store(dst);break;
          case "not":push(val(a.get(0)));mv.visitInsn(ICONST_1);mv.visitInsn(IXOR);store(dst);break;
          case "length":push(val(a.get(0)));mv.visitMethodInsn(INVOKEVIRTUAL,ARRAY,"length","()I",false);store(dst);break;
          case "load":push(val(a.get(0)));push(val(a.get(1)));mv.visitMethodInsn(INVOKEVIRTUAL,ARRAY,"get","(I)I",false);store(dst);break;
          case "store":push(val(a.get(0)));push(val(a.get(1)));push(val(a.get(2)));mv.visitMethodInsn(INVOKEVIRTUAL,ARRAY,"with","(II)L"+ARRAY+";",false);store(a.get(0).getAsString());break;
          case "call":case "call_multi":{String callee=a.get(0).getAsString();JsonObject sig=signatures.get(callee);JsonArray cparams=sig.getAsJsonArray("params"), cret=sig.getAsJsonArray("returns");for(int k=1;k<a.size();k++)push(val(a.get(k)));mv.visitMethodInsn(INVOKESTATIC,owner,callee,methodDesc(cparams,cret),false);if(op.equals("call"))store(dst);else{String[] targets=G.fromJson(i.get("dst"),String[].class);for(int k=targets.length-1;k>=0;k--){mv.visitInsn(DUP);mv.visitLdcInsn(k);mv.visitInsn(IALOAD);store(targets[k]);}mv.visitInsn(POP);}break;}
          case "jmp":mv.visitJumpInsn(GOTO,labels.get(a.get(0).getAsString()));term=true;break;
          case "br":push(val(a.get(0)));mv.visitJumpInsn(IFNE,labels.get(a.get(1).getAsString()));mv.visitJumpInsn(GOTO,labels.get(a.get(2).getAsString()));term=true;break;
          case "return":if(a.size()==0)mv.visitInsn(RETURN);else if(a.size()==1){push(val(a.get(0)));mv.visitInsn(operandType(val(a.get(0))).equals("int[]")?ARETURN:IRETURN);}else{mv.visitLdcInsn(a.size());mv.visitIntInsn(NEWARRAY,T_INT);for(int k=0;k<a.size();k++){mv.visitInsn(DUP);mv.visitLdcInsn(k);push(val(a.get(k)));mv.visitInsn(IASTORE);}mv.visitInsn(ARETURN);}term=true;break;
          case "assert":case "assume":break;
          default:throw new IllegalArgumentException("Unsupported IR op: "+op);
        }
      }
      if(!term){int idx=blockIndex;if(idx+1<blocks.size())mv.visitJumpInsn(GOTO,labels.get(blocks.get(idx+1).getAsJsonObject().get("name").getAsString()));else if(rs.size()==0)mv.visitInsn(RETURN);else if(rs.size()==1){String n=rs.get(0).getAsJsonObject().get("name").getAsString();mv.visitVarInsn(loadOp(types.get(n)),slots.get(n));mv.visitInsn(types.get(n).equals("int[]")?ARETURN:IRETURN);}else{mv.visitLdcInsn(rs.size());mv.visitIntInsn(NEWARRAY,T_INT);for(int k=0;k<rs.size();k++){mv.visitInsn(DUP);mv.visitLdcInsn(k);String n=rs.get(k).getAsJsonObject().get("name").getAsString();mv.visitVarInsn(ILOAD,slots.get(n));mv.visitInsn(IASTORE);}mv.visitInsn(ARETURN);}}
    }
    mv.visitMaxs(0,0);mv.visitEnd();
  }
  static Object val(JsonElement e){if(e.isJsonPrimitive()){JsonPrimitive p=e.getAsJsonPrimitive();if(p.isBoolean())return p.getAsBoolean();if(p.isNumber())return p.getAsInt();return p.getAsString();}throw new IllegalArgumentException("Invalid operand");}
  static void emitMain(JsonObject main){
    JsonArray ps=main.getAsJsonArray("params"), rs=main.getAsJsonArray("returns");
    for(JsonElement p:ps){
      String t=p.getAsJsonObject().get("type").getAsString();
      if(!Set.of("int","int[]").contains(t)) return;
    }

    // JVM entry point. Each Funny parameter is read from the corresponding
    // command-line argument. Arrays use comma-separated integers (e.g. "1,2,3").
    mv=cw.visitMethod(ACC_PUBLIC|ACC_STATIC,"main","([Ljava/lang/String;)V",null,null);
    mv.visitCode();

    for(int k=0;k<ps.size();k++){
      String t=ps.get(k).getAsJsonObject().get("type").getAsString();
      Label supplied=new Label(), ready=new Label();

      mv.visitVarInsn(ALOAD,0);
      mv.visitInsn(ARRAYLENGTH);
      mv.visitLdcInsn(k);
      mv.visitJumpInsn(IF_ICMPGT,supplied);

      // Missing arguments have deterministic defaults.
      if(t.equals("int")) mv.visitInsn(ICONST_0);
      else mv.visitMethodInsn(INVOKESTATIC,ARRAY,"empty","()L"+ARRAY+";",false);
      mv.visitJumpInsn(GOTO,ready);

      mv.visitLabel(supplied);
      mv.visitVarInsn(ALOAD,0);
      mv.visitLdcInsn(k);
      mv.visitInsn(AALOAD);
      if(t.equals("int"))
        mv.visitMethodInsn(INVOKESTATIC,"java/lang/Integer","parseInt","(Ljava/lang/String;)I",false);
      else
        mv.visitMethodInsn(INVOKESTATIC,ARRAY,"parse","(Ljava/lang/String;)L"+ARRAY+";",false);
      mv.visitLabel(ready);
    }

    mv.visitMethodInsn(INVOKESTATIC,owner,"main",methodDesc(ps,rs),false);

    if(rs.size()==1){
      String t=rs.get(0).getAsJsonObject().get("type").getAsString();
      mv.visitVarInsn(t.equals("int[]")?ASTORE:ISTORE,1);
      mv.visitFieldInsn(GETSTATIC,"java/lang/System","out","Ljava/io/PrintStream;");
      mv.visitVarInsn(t.equals("int[]")?ALOAD:ILOAD,1);
      if(t.equals("int"))
        mv.visitMethodInsn(INVOKEVIRTUAL,"java/io/PrintStream","println","(I)V",false);
      else
        mv.visitMethodInsn(INVOKEVIRTUAL,"java/io/PrintStream","println","(Ljava/lang/Object;)V",false);
    } else if(rs.size()>1){
      mv.visitVarInsn(ASTORE,1);
      mv.visitVarInsn(ALOAD,1);
      mv.visitMethodInsn(INVOKESTATIC,"java/util/Arrays","toString","([I)Ljava/lang/String;",false);
      mv.visitVarInsn(ASTORE,1);
      mv.visitFieldInsn(GETSTATIC,"java/lang/System","out","Ljava/io/PrintStream;");
      mv.visitVarInsn(ALOAD,1);
      mv.visitMethodInsn(INVOKEVIRTUAL,"java/io/PrintStream","println","(Ljava/lang/String;)V",false);
    }
    mv.visitInsn(RETURN);
    mv.visitMaxs(0,0);
    mv.visitEnd();
  }
  public static void main(String[] args)throws Exception{if(args.length!=3)throw new IllegalArgumentException("usage: AsmEmitter input.json output.class internalClassName");root=JsonParser.parseString(Files.readString(Path.of(args[0]))).getAsJsonObject();owner=args[2].replace('.','/');for(JsonElement e:root.getAsJsonArray("signatures")){JsonObject s=e.getAsJsonObject();signatures.put(s.get("name").getAsString(),s);}cw=new ClassWriter(ClassWriter.COMPUTE_FRAMES|ClassWriter.COMPUTE_MAXS);cw.visit(V17,ACC_PUBLIC|ACC_FINAL|ACC_SUPER,owner,null,"java/lang/Object",null);MethodVisitor init=cw.visitMethod(ACC_PRIVATE,"<init>","()V",null,null);init.visitCode();init.visitVarInsn(ALOAD,0);init.visitMethodInsn(INVOKESPECIAL,"java/lang/Object","<init>","()V",false);init.visitInsn(RETURN);init.visitMaxs(0,0);init.visitEnd();for(JsonElement e:root.getAsJsonArray("functions"))emitFunction(e.getAsJsonObject());if(root.has("main"))emitMain(root.getAsJsonObject("main"));cw.visitEnd();Files.createDirectories(Path.of(args[1]).toAbsolutePath().getParent());Files.write(Path.of(args[1]),cw.toByteArray());}
}
