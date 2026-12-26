// Stands in for the emulator: plan.txt holds "<seconds> <exit code>". Writes down what it was given.
using System;using System.IO;using System.Threading;
#if MODERN
[assembly: System.Reflection.AssemblyFileVersion("9.9.9")]
#endif
class Fake{static int Main(string[] a){
 File.WriteAllLines("got.txt",a);
 File.WriteAllText("got_env.txt",Environment.GetEnvironmentVariable("KYTY_SHADER_THREADS")+"|"+Environment.CurrentDirectory);
 var p=File.ReadAllText("plan.txt").Split(' ');
 Thread.Sleep(int.Parse(p[0])*1000);var c=int.Parse(p[1]);if(c!=0)Console.Error.WriteLine("fake failure <b>text</b>");return c;}}
