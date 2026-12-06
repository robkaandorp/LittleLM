namespace LittleLM.Core;

/// <summary>
/// A character-level tokenizer: every character is a token. The vocabulary is the set of
/// distinct characters in the training text, sorted by code point so that IDs are deterministic.
/// </summary>
/// <remarks>
/// <para>
/// Text enters a language model only as integer IDs. The model never sees letters; it sees
/// the number 36 where a reader sees <c>'e'</c>. The tokenizer is the only place where the two
/// worlds meet, and it is deliberately the simplest possible one: a lookup in both directions.
/// </para>
/// <para>
/// Subword tokenisation (BPE, 2016) is what production models use to trade vocabulary size
/// against sequence length. For a first model, characters keep the vocabulary tiny (~65 symbols
/// for Shakespeare) and the tokenizer trivial — see D-007.
/// </para>
/// </remarks>
public sealed class Tokenizer
{
    private readonly char[] _chars;
    private readonly Dictionary<char, int> _ids;

    private Tokenizer(IEnumerable<char> characters)
    {
        _chars = characters.ToArray();
        _ids = new Dictionary<char, int>(_chars.Length);
        for (var i = 0; i < _chars.Length; i++)
        {
            _ids[_chars[i]] = i;
        }
    }

    /// <summary>Builds the vocabulary from the distinct characters of <paramref name="text"/>, in code-point order.</summary>
    public static Tokenizer FromText(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            throw new ArgumentException("Cannot build a tokenizer from empty text.");
        }

        return new Tokenizer(text.Distinct().OrderBy(c => c));
    }

    /// <summary>Builds a tokenizer from an explicit character set; the ID of a character is its position in the string.</summary>
    public static Tokenizer FromCharacters(string characters)
    {
        if (string.IsNullOrEmpty(characters))
        {
            throw new ArgumentException("A tokenizer needs at least one character.");
        }

        if (characters.Distinct().Count() != characters.Length)
        {
            throw new ArgumentException("The character set contains duplicates.");
        }

        return new Tokenizer(characters);
    }

    /// <summary>The characters, in ID order.</summary>
    public ReadOnlySpan<char> Characters => _chars;

    /// <summary>Number of distinct characters = size of the embedding table's first dimension.</summary>
    public int VocabSize => _chars.Length;

    public int IdOf(char c) =>
        _ids.TryGetValue(c, out var id) ? id : throw new ArgumentException($"'{c}' (U+{(int)c:X4}) is not in the vocabulary.");

    public char CharOf(int id) =>
        (uint)id < (uint)_chars.Length ? _chars[id] : throw new ArgumentException($"Token id {id} is outside a vocabulary of {VocabSize}.");

    /// <summary>Text → token IDs. Throws on a character the vocabulary does not know (never silently substitutes).</summary>
    public int[] Encode(string text)
    {
        var ids = new int[text.Length];
        for (var i = 0; i < text.Length; i++)
        {
            ids[i] = IdOf(text[i]);
        }

        return ids;
    }

    /// <summary>Token IDs → text.</summary>
    public string Decode(ReadOnlySpan<int> ids)
    {
        var chars = new char[ids.Length];
        for (var i = 0; i < ids.Length; i++)
        {
            chars[i] = CharOf(ids[i]);
        }

        return new string(chars);
    }

    public override string ToString() => $"character tokenizer, {VocabSize} symbols";
}
