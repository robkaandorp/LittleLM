using System.Runtime.CompilerServices;

// M9's performance tests exercise the internal direct-layout and gradient-sink primitives
// directly, so they do not need a slow public wrapper or reflection to reach them.
[assembly: InternalsVisibleTo("LittleLM.Tests")]
