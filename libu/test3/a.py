import clr
clr.AddReference("clrclass")


import System
from MyFirstPlugin import HelloWorld, 委托类型
from System.Reflection import Assembly, AssemblyName, TypeAttributes, FieldAttributes, MethodAttributes, CallingConventions, PropertyAttributes, ParameterAttributes
from System.Reflection.Emit import AssemblyBuilderAccess, AssemblyBuilder, ModuleBuilder, TypeBuilder, FieldBuilder, MethodBuilder, PropertyBuilder, ConstructorBuilder, ILGenerator, OpCodes, ParameterBuilder, LocalBuilder

assemly = Assembly.LoadFile("C:\\Users\\wdy\\Desktop\\clrclass.dll")

methods = assemly.GetType("MyFirstPlugin.委托类型").GetMethods()

invoke = assemly.GetType("MyFirstPlugin.委托类型").GetMethod("Invoke")
for method in methods:
    print(method)


methods = assemly.GetType("MyFirstPlugin.HelloWorld").GetMethods()
for method in methods:
    print(method)


程序集名称 = "Zhu测试函数"
程序集 = System.AppDomain.CurrentDomain.DefineDynamicAssembly(AssemblyName(程序集名称), AssemblyBuilderAccess.RunAndSave)
模块 = 程序集.DefineDynamicModule(程序集名称, 程序集名称 + ".dll")

def 保存程序集():
    程序集.Save(程序集名称 + ".dll")
    print(f"保存程序集：{程序集名称}.dll")


def 测试():
    print("鹅鹅鹅！！！！")

def 测试2():
    print("鹅鹅鹅222222222！！！！")

a = HelloWorld()
a.action = System.Action(测试)
a.action2 = 委托类型(测试2)
a.函数()


class ClrClass(System.Object):
    __namespace__ = "MyFirstPlugin"

    @clr.clrmethod(None,[])
    def test(self):
        print("函数")
        

    @clr.clrattribute(None,[])
    def test2(self):
        print("函数2")



t = ClrClass()

c=t.GetType().GetMethod("test") # 不能用
print(c)

def 添加命令():

    类型 = 模块.DefineType("HelloWorld", TypeAttributes.Public)

    字段 = 类型.DefineField("func", 委托类型, FieldAttributes.Public| FieldAttributes.Static) 
    方法 = 类型.DefineMethod("函数", MethodAttributes.Public|MethodAttributes.Static, System.Void, []) 

    IL = 方法.GetILGenerator()

    IL.Emit(OpCodes.Ldsfld, 字段)
    IL.Emit(OpCodes.Callvirt, invoke)
    IL.Emit(OpCodes.Ret)

    classType = 类型.CreateType()



添加命令()
保存程序集()