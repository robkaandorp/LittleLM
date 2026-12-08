namespace LittleLM.Core;

/// <summary>
/// The small set of Python values a PyTorch checkpoint uses: primitives, tuples, lists, dictionaries,
/// and references to global classes. This is a data description, not a way to execute Python.
/// </summary>
internal sealed record PythonGlobal(string Module, string Name)
{
    public override string ToString() => $"{Module}.{Name}";
}

/// <summary>A <c>torch.*Storage</c> named by a pickle persistent ID.</summary>
internal sealed record PickleStorage(string Kind, string Key, long Count);

/// <summary>
/// A tensor reconstructed by <c>_rebuild_tensor_v2</c>. It refers to a storage blob in the ZIP; the
/// bytes are only read when a value is requested, so a checkpoint's optimiser state does not get
/// copied just because it exists.
/// </summary>
internal sealed record PickleTensor(
    PickleStorage Storage,
    long Offset,
    IReadOnlyList<long> Shape,
    IReadOnlyList<long> Stride,
    bool RequiresGrad);

/// <summary>A Python object the importer does not need to instantiate (e.g. an argparse namespace).</summary>
internal sealed class PythonObject(PythonGlobal type, IReadOnlyList<object?> arguments)
{
    public PythonGlobal Type { get; }
        = type;

    public IReadOnlyList<object?> Arguments { get; }
        = arguments;

    public object? State { get; set; }
}

/// <summary>
/// A deliberately small Python pickle reader for PyTorch's ZIP checkpoints.
/// </summary>
/// <remarks>
/// <para>
/// The ZIP written by <c>torch.save</c> has a <c>data.pkl</c> opcode stream and one raw storage blob
/// per tensor. This reader implements the protocol-2/3/4/5 opcodes used by that stream. It does not
/// call Python, import modules, or implement arbitrary <c>REDUCE</c> callables: the only callables
/// recognised are the tensor, storage, collection and namespace builders below. An unknown global
/// becomes a <see cref="PythonObject"/> and cannot execute code.
/// </para>
/// <para>
/// Pickle is a stack machine, so the implementation mirrors it: push values, memoise them, and let
/// a small number of opcodes combine them. Every offset in an error points back into the pickle
/// stream, which makes an unsupported checkpoint diagnosable without a Python installation.
/// </para>
/// </remarks>
internal sealed class PickleReader
{
    private static readonly object Mark = new();

    private readonly byte[] _data;
    private readonly List<object?> _stack = [];
    private readonly List<object?> _memo = [];
    private int _position;

    private PickleReader(byte[] data)
    {
        _data = data;
    }

    internal static object? Read(byte[] data)
    {
        ArgumentNullException.ThrowIfNull(data);
        var reader = new PickleReader(data);
        return reader.Run();
    }

    private object? Run()
    {
        while (_position < _data.Length)
        {
            var opcodeOffset = _position;
            var opcode = _data[_position++];
            switch (opcode)
            {
                case 0x80: // PROTO
                    _ = ReadByte();
                    break;
                case 0x95: // FRAME: the payload follows inline; length is informational here.
                    _ = ReadUInt64LittleEndian();
                    break;
                case (byte)'.': // STOP
                    return Pop();
                case (byte)'(': // MARK
                    _stack.Add(Mark);
                    break;
                case (byte)')': // EMPTY_TUPLE
                    _stack.Add(Array.Empty<object?>());
                    break;
                case (byte)']': // EMPTY_LIST
                    _stack.Add(new List<object?>());
                    break;
                case (byte)'}': // EMPTY_DICT
                    _stack.Add(new Dictionary<object, object?>());
                    break;
                case 0x8F: // EMPTY_SET
                    _stack.Add(new List<object?>());
                    break;
                case (byte)'N': // NONE
                    _stack.Add(null);
                    break;
                case 0x88: // NEWTRUE
                    _stack.Add(true);
                    break;
                case 0x89: // NEWFALSE
                    _stack.Add(false);
                    break;
                case (byte)'K': // BININT1
                    _stack.Add((int)ReadByte());
                    break;
                case (byte)'M': // BININT2
                    _stack.Add((int)ReadUInt16LittleEndian());
                    break;
                case (byte)'J': // BININT
                    _stack.Add(ReadInt32LittleEndian());
                    break;
                case (byte)'G': // BINFLOAT (big-endian)
                    _stack.Add(BitConverter.Int64BitsToDouble(ReadInt64BigEndian()));
                    break;
                case (byte)'I': // INT
                    _stack.Add(ParsePythonInt(ReadAsciiLine()));
                    break;
                case (byte)'L': // LONG
                    _stack.Add(ParsePythonLong(ReadAsciiLine()));
                    break;
                case 0x8A: // LONG1
                {
                    var count = ReadByte();
                    _stack.Add(ReadLongLittleEndian(count));
                }
                break;
                case 0x8B: // LONG4
                {
                    var count = ReadInt32LittleEndian();
                    if (count < 0)
                    {
                        throw Invalid("A negative LONG4 length is not a valid integer.");
                    }

                    _stack.Add(ReadLongLittleEndian(count));
                }
                break;
                case (byte)'U': // SHORT_BINSTRING (protocol 1)
                {
                    var count = ReadByte();
                    _stack.Add(ReadString(count));
                }
                break;
                case (byte)'T': // BINSTRING
                {
                    var count = ReadInt32LittleEndian();
                    _stack.Add(ReadString(count));
                }
                break;
                case (byte)'S': // STRING
                    _stack.Add(Unquote(ReadAsciiLine()));
                    break;
                case (byte)'V': // UNICODE
                    _stack.Add(DecodeRawUnicode(ReadAsciiLine()));
                    break;
                case (byte)'X': // BINUNICODE
                {
                    var count = ReadInt32LittleEndian();
                    if (count < 0)
                    {
                        throw Invalid("A negative BINUNICODE length is not valid.");
                    }

                    _stack.Add(ReadUtf8(count));
                }
                break;
                case 0x8C: // SHORT_BINUNICODE
                    _stack.Add(ReadUtf8(ReadByte()));
                    break;
                case (byte)'C': // SHORT_BINBYTES
                    _stack.Add(ReadBytes(ReadByte()));
                    break;
                case (byte)'B': // BINBYTES
                {
                    var count = ReadInt32LittleEndian();
                    if (count < 0)
                    {
                        throw Invalid("A negative BINBYTES length is not valid.");
                    }

                    _stack.Add(ReadBytes(count));
                }
                break;
                case 0x8D: // BINBYTES8
                {
                    var count = ReadUInt64LittleEndian();
                    if (count > int.MaxValue)
                    {
                        throw Invalid("A byte string larger than 2 GB is not supported.");
                    }

                    _stack.Add(ReadBytes((int)count));
                }
                break;
                case 0x96: // BYTEARRAY8
                {
                    var count = ReadUInt64LittleEndian();
                    if (count > int.MaxValue)
                    {
                        throw Invalid("A byte array larger than 2 GB is not supported.");
                    }

                    _stack.Add(ReadBytes((int)count));
                }
                break;
                case (byte)'q': // BINPUT
                    SetMemo(ReadByte());
                    break;
                case (byte)'r': // LONG_BINPUT
                    SetMemo(ReadInt32LittleEndian());
                    break;
                case 0x94: // MEMOIZE
                    SetMemo(_memo.Count);
                    break;
                case (byte)'h': // BINGET
                    _stack.Add(GetMemo(ReadByte()));
                    break;
                case (byte)'j': // LONG_BINGET
                    _stack.Add(GetMemo(ReadInt32LittleEndian()));
                    break;
                case (byte)'p': // PUT
                    SetMemo(int.Parse(ReadAsciiLine(), System.Globalization.CultureInfo.InvariantCulture));
                    break;
                case (byte)'g': // GET
                    _stack.Add(GetMemo(int.Parse(ReadAsciiLine(), System.Globalization.CultureInfo.InvariantCulture)));
                    break;
                case 0x85: // TUPLE1
                    _stack.Add(TupleFrom([Pop()]));
                    break;
                case 0x86: // TUPLE2
                {
                    var b = Pop();
                    var a = Pop();
                    _stack.Add(TupleFrom([a, b]));
                }
                break;
                case 0x87: // TUPLE3
                {
                    var c = Pop();
                    var b = Pop();
                    var a = Pop();
                    _stack.Add(TupleFrom([a, b, c]));
                }
                break;
                case (byte)'t': // TUPLE
                {
                    var items = PopToMark();
                    _stack.Add(items);
                }
                break;
                case (byte)'l': // LIST
                {
                    var items = PopToMark();
                    _stack.Add(new List<object?>(items));
                }
                break;
                case (byte)'d': // DICT
                {
                    var items = PopToMark();
                    _stack.Add(PairsToDictionary(items));
                }
                break;
                case (byte)'a': // APPEND
                {
                    var value = Pop();
                    if (Peek() is not List<object?> list)
                    {
                        throw Invalid("APPEND expects a list below the value.");
                    }

                    list.Add(value);
                }
                break;
                case (byte)'e': // APPENDS
                {
                    var items = PopToMark();
                    var index = _stack.Count - 1;
                    if (index < 0 || _stack[index] is not List<object?> list)
                    {
                        throw Invalid("APPENDS expects a list below the marked values.");
                    }

                    list.AddRange(items);
                }
                break;
                case (byte)'s': // SETITEM
                {
                    var value = Pop();
                    var key = Pop();
                    if (Peek() is not Dictionary<object, object?> dict)
                    {
                        throw Invalid("SETITEM expects a dictionary below the key.");
                    }

                    dict[key!] = value;
                }
                break;
                case (byte)'u': // SETITEMS
                {
                    var items = PopToMark();
                    var index = _stack.Count - 1;
                    if (index < 0 || _stack[index] is not Dictionary<object, object?> dict)
                    {
                        throw Invalid("SETITEMS expects a dictionary below the marked items.");
                    }

                    AddToDictionary(dict, items);
                }
                break;
                case 0x90: // ADDITEMS
                {
                    var items = PopToMark();
                    var index = _stack.Count - 1;
                    if (index < 0 || _stack[index] is not List<object?> set)
                    {
                        throw Invalid("ADDITEMS expects a set/list below the marked values.");
                    }

                    set.AddRange(items);
                }
                break;
                case 0x91: // FROZENSET
                {
                    var items = PopToMark();
                    _stack.Add(new List<object?>(items));
                }
                break;
                case (byte)'0': // POP
                    _ = Pop();
                    break;
                case (byte)'1': // POP_MARK
                    _ = PopToMark();
                    break;
                case (byte)'2': // DUP
                    _stack.Add(Peek());
                    break;
                case (byte)'c': // GLOBAL
                {
                    var module = ReadAsciiLine();
                    var name = ReadAsciiLine();
                    _stack.Add(new PythonGlobal(module, name));
                }
                break;
                case 0x93: // STACK_GLOBAL
                {
                    var name = Pop();
                    var module = Pop();
                    _stack.Add(new PythonGlobal(Convert.ToString(module) ?? "", Convert.ToString(name) ?? ""));
                }
                break;
                case (byte)'R': // REDUCE
                {
                    var args = AsTuple(Pop());
                    var callable = Pop();
                    _stack.Add(Reduce(callable, args));
                }
                break;
                case 0x81: // NEWOBJ
                {
                    var args = AsTuple(Pop());
                    var cls = Pop();
                    _stack.Add(NewObject(cls, args));
                }
                break;
                case 0x92: // NEWOBJ_EX
                {
                    var kwargs = Pop();
                    var args = AsTuple(Pop());
                    var cls = Pop();
                    _ = kwargs;
                    _stack.Add(NewObject(cls, args));
                }
                break;
                case (byte)'b': // BUILD: updates the object below the state in place.
                {
                    var state = Pop();
                    if (_stack.Count == 0)
                    {
                        throw Invalid("BUILD has no object to update.");
                    }

                    ApplyBuild(_stack[^1], state);
                }
                break;
                case (byte)'P': // PERSID
                    _stack.Add(PersistentLoad(ReadAsciiLine()));
                    break;
                case (byte)'Q': // BINPERSID
                    _stack.Add(PersistentLoad(Pop()));
                    break;
                case 0x97: // NEXT_BUFFER
                case 0x98: // READONLY_BUFFER
                    throw Invalid("Out-of-band pickle buffers are not supported; save with an older torch version or pickle protocol.");
                default:
                    throw Invalid($"Unsupported pickle opcode 0x{opcode:X2} at offset {opcodeOffset}.");
            }
        }

        throw new InvalidDataException("The pickle stream ended without STOP.");
    }

    private static object?[] TupleFrom(object?[] items)
    {
        // TUPLE1/2/3 consume their operands (including a preceding mark if any); the pickle
        // specification says the values are replaced by the tuple.
        return items;
    }

    private object?[] PopToMark()
    {
        var mark = _stack.LastIndexOf(Mark);
        if (mark < 0)
        {
            throw Invalid("Expected MARK before the marked items.");
        }

        var items = _stack.GetRange(mark + 1, _stack.Count - mark - 1).ToArray();
        _stack.RemoveRange(mark, _stack.Count - mark);
        return items;
    }

    private static Dictionary<object, object?> PairsToDictionary(object?[] items)
    {
        if (items.Length % 2 != 0)
        {
            throw new InvalidDataException("A DICT opcode needs an even number of key/value items.");
        }

        var dict = new Dictionary<object, object?>();
        AddToDictionary(dict, items);
        return dict;
    }

    private static void AddToDictionary(Dictionary<object, object?> dict, object?[] items)
    {
        for (var i = 0; i < items.Length; i += 2)
        {
            dict[items[i]!] = items[i + 1];
        }
    }

    private object? Reduce(object? callable, object?[] args)
    {
        if (callable is not PythonGlobal global)
        {
            throw Invalid($"REDUCE expected a global callable, got {Describe(callable)}.");
        }

        var name = global.Name;
        if (name is "_rebuild_tensor_v2" or "_rebuild_tensor_v3" or "_rebuild_tensor")
        {
            return RebuildTensor(args);
        }

        if (name == "_rebuild_parameter")
        {
            if (args.Length < 1 || args[0] is not PickleTensor tensor)
            {
                throw Invalid("_rebuild_parameter did not receive a tensor.");
            }

            return tensor with { RequiresGrad = args.Length > 1 && args[1] is true };
        }

        if (name is "OrderedDict" or "OrderedDict.fromkeys")
        {
            return new Dictionary<object, object?>();
        }

        if (name is "Namespace")
        {
            return new PythonObject(global, args);
        }

        if (name is "Size")
        {
            return args.Length == 1 && args[0] is object?[] tuple ? tuple : args;
        }

        if (name is "dtype")
        {
            return new PythonObject(global, args);
        }

        if (name is "device")
        {
            return args.Length > 0 ? args[0] : null;
        }

        // Any other global is data, not executable code. The importer only reads known names from
        // configuration dictionaries, so leaving an opaque object here is safe and useful.
        return new PythonObject(global, args);
    }

    private static PickleTensor RebuildTensor(object?[] args)
    {
        if (args.Length < 4 || args[0] is not PickleStorage storage)
        {
            throw new InvalidDataException("_rebuild_tensor did not receive a storage and shape.");
        }

        var shape = Longs(args[2]);
        var stride = Longs(args[3]);
        if (shape.Length != stride.Length)
        {
            throw new InvalidDataException($"Tensor shape rank {shape.Length} does not match stride rank {stride.Length}.");
        }

        return new PickleTensor(
            storage,
            Convert.ToInt64(args[1], System.Globalization.CultureInfo.InvariantCulture),
            shape,
            stride,
            args.Length > 4 && args[4] is true);
    }

    private static object? NewObject(object? cls, object?[] args) =>
        cls is PythonGlobal global ? new PythonObject(global, args) : new PythonObject(new PythonGlobal("", "object"), args);

    private static void ApplyBuild(object? instance, object? state)
    {
        // Reconstructed tensors carry their metadata in the REDUCE arguments; PyTorch writes an
        // empty state dict for them. Namespaces and opaque objects may carry a state dictionary,
        // which is kept for diagnostics but never executed.
        if (instance is PythonObject obj)
        {
            obj.State = state;
        }
        else if (instance is Dictionary<object, object?> dict && state is Dictionary<object, object?> values)
        {
            foreach (var (key, value) in values)
            {
                dict[key] = value;
            }
        }
    }

    private static PickleStorage PersistentLoad(object? pid)
    {
        if (pid is not object?[] tuple || tuple.Length < 5 || Convert.ToString(tuple[0]) != "storage")
        {
            throw new InvalidDataException($"Unsupported pickle persistent ID: {Describe(pid)}.");
        }

        var type = tuple[1] switch
        {
            PythonGlobal global => global.Name,
            string name => name,
            _ => "UnknownStorage",
        };
        var key = Convert.ToString(tuple[2], System.Globalization.CultureInfo.InvariantCulture) ?? "";
        var count = Convert.ToInt64(tuple[4], System.Globalization.CultureInfo.InvariantCulture);
        return new PickleStorage(type, key, count);
    }

    private static long[] Longs(object? value) => value switch
    {
        object?[] tuple => tuple.Select(v => Convert.ToInt64(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray(),
        List<object?> list => list.Select(v => Convert.ToInt64(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray(),
        _ => throw new InvalidDataException($"Expected a shape/stride tuple, got {Describe(value)}."),
    };

    private static object?[] AsTuple(object? value) => value switch
    {
        object?[] tuple => tuple,
        List<object?> list => list.ToArray(),
        _ => throw new InvalidDataException($"Expected a tuple of arguments, got {Describe(value)}."),
    };

    private object? Pop()
    {
        if (_stack.Count == 0)
        {
            throw Invalid("The pickle stack is empty.");
        }

        var value = _stack[^1];
        _stack.RemoveAt(_stack.Count - 1);
        return value;
    }

    private object? Peek() => _stack.Count > 0 ? _stack[^1] : throw Invalid("The pickle stack is empty.");

    private void SetMemo(int index)
    {
        if (index < 0 || _stack.Count == 0)
        {
            throw Invalid("Cannot memoise an empty stack.");
        }

        while (_memo.Count <= index)
        {
            _memo.Add(null);
        }

        _memo[index] = _stack[^1];
    }

    private object? GetMemo(int index) =>
        (uint)index < (uint)_memo.Count ? _memo[index] : throw Invalid($"Memo index {index} has not been defined.");

    private byte ReadByte() =>
        _position < _data.Length ? _data[_position++] : throw Invalid("Unexpected end of pickle data.");

    private byte[] ReadBytes(int count) => ReadBytes((long)count);

    private byte[] ReadBytes(long count)
    {
        if (count < 0 || count > _data.Length - _position)
        {
            throw Invalid($"Cannot read {count} bytes at offset {_position}.");
        }

        var result = new byte[count];
        Array.Copy(_data, _position, result, 0, (int)count);
        _position += (int)count;
        return result;
    }

    private string ReadUtf8(int count) => System.Text.Encoding.UTF8.GetString(ReadBytes(count));

    private string ReadString(int count) => System.Text.Encoding.Latin1.GetString(ReadBytes(count));

    private string ReadAsciiLine()
    {
        var start = _position;
        while (_position < _data.Length && _data[_position] != (byte)'\n')
        {
            _position++;
        }

        if (_position >= _data.Length)
        {
            throw Invalid("Unterminated text line in pickle.");
        }

        var result = System.Text.Encoding.ASCII.GetString(_data, start, _position - start);
        _position++;
        return result;
    }

    private static string Unquote(string text)
    {
        if (text.Length >= 2 && ((text[0] == '\'' && text[^1] == '\'') || (text[0] == '"' && text[^1] == '"')))
        {
            text = text[1..^1];
        }

        return text.Replace("\\n", "\n").Replace("\\'", "'").Replace("\\\"", "\"").Replace("\\\\", "\\");
    }

    private static string DecodeRawUnicode(string text) =>
        System.Text.RegularExpressions.Regex.Unescape(text);

    private static int ParsePythonInt(string text) => int.Parse(text, System.Globalization.CultureInfo.InvariantCulture);

    private static long ParsePythonLong(string text) =>
        long.Parse(text.TrimEnd('L', 'l'), System.Globalization.CultureInfo.InvariantCulture);

    private long ReadLongLittleEndian(int count)
    {
        if (count == 0)
        {
            return 0;
        }

        if (count > 8)
        {
            throw Invalid($"Integer width {count} is too large.");
        }

        var bytes = ReadBytes(count);
        long value = bytes[^1] < 0x80 ? 0 : -1;
        for (var i = count - 1; i >= 0; i--)
        {
            value = (value << 8) | bytes[i];
        }

        return value;
    }

    private int ReadInt32LittleEndian()
    {
        var bytes = ReadBytes(4);
        return bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);
    }

    private ushort ReadUInt16LittleEndian()
    {
        var bytes = ReadBytes(2);
        return (ushort)(bytes[0] | (bytes[1] << 8));
    }

    private long ReadInt64BigEndian()
    {
        long value = 0;
        foreach (var b in ReadBytes(8))
        {
            value = (value << 8) | b;
        }

        return value;
    }

    private ulong ReadUInt64LittleEndian()
    {
        var value = 0UL;
        var bytes = ReadBytes(8);
        for (var i = 0; i < 8; i++)
        {
            value |= (ulong)bytes[i] << (8 * i);
        }

        return value;
    }

    private InvalidDataException Invalid(string message) =>
        new($"Pickle data at offset {_position}: {message}");

    private static string Describe(object? value) => value switch
    {
        null => "null",
        PythonGlobal global => global.ToString(),
        _ => value.GetType().Name,
    };
}