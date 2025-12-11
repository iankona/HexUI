using System;

namespace MyFirstPlugin
{
    public delegate void 委托类型();
    public class HelloWorld
    {
        public static void 方法()
        {
            Console.WriteLine("aaaaaaaa");

        }

        public static Action action;
        public static 委托类型 action2;
        public static 委托类型 action3 = new 委托类型(方法);
        public static void 函数()
        {
            HelloWorld.action();
            HelloWorld.action2();
        }
    }
}
