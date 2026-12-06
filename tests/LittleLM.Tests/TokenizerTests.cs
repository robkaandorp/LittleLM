using LittleLM.Core;

namespace LittleLM.Tests;

public sealed class TokenizerTests
{
    [Fact]
    public void VocabularyIsTheDistinctCharactersInCodePointOrder()
    {
        var t = Tokenizer.FromText("banana");

        Assert.Equal(new[] { 'a', 'b', 'n' }, t.Characters.ToArray());
        Assert.Equal(3, t.VocabSize);
    }

    [Fact]
    public void EncodeThenDecodeRoundTripsAnyText()
    {
        const string text = "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer…";
        var t = Tokenizer.FromText(text + "The quick brown fox jumps over the lazy dog. 0123 ñ Ü");

        Assert.Equal(text, t.Decode(t.Encode(text)));
    }

    [Fact]
    public void EncodeThenDecodeRoundTripsTheTrainingText()
    {
        const string text = "O Romeo, Romeo! wherefore art thou Romeo?\n";
        var t = Tokenizer.FromText(text);

        Assert.Equal(text, t.Decode(t.Encode(text)));
    }

    [Fact]
    public void IdsAreStableAndBounded()
    {
        var t = Tokenizer.FromText("hello world");

        foreach (var id in t.Encode("hello world"))
        {
            Assert.InRange(id, 0, t.VocabSize - 1);
        }

        Assert.True(t.IdOf(' ') < t.IdOf('d'));   // space (U+0020) sorts before 'd' (U+0064)
    }

    [Fact]
    public void IdAndCharAreInverses()
    {
        var t = Tokenizer.FromCharacters("abc");

        Assert.Equal(1, t.IdOf('b'));
        Assert.Equal('c', t.CharOf(2));
        Assert.Equal('a', t.CharOf(t.IdOf('a')));
    }

    [Fact]
    public void EncodeRejectsUnknownCharacters()
    {
        var t = Tokenizer.FromText("abc");

        var ex = Assert.Throws<ArgumentException>(() => t.Encode("abd"));
        Assert.Contains("'d'", ex.Message);
    }

    [Fact]
    public void DecodeRejectsUnknownIds()
    {
        var t = Tokenizer.FromText("abc");

        Assert.Throws<ArgumentException>(() => t.Decode([3]));
    }

    [Fact]
    public void FromCharactersKeepsTheGivenOrderAndRejectsDuplicates()
    {
        var t = Tokenizer.FromCharacters("zyx");

        Assert.Equal(new[] { 'z', 'y', 'x' }, t.Characters.ToArray());
        Assert.Throws<ArgumentException>(() => Tokenizer.FromCharacters("aab"));
    }

    [Fact]
    public void EmptyTextIsRejected()
    {
        Assert.Throws<ArgumentException>(() => Tokenizer.FromText(""));
    }

    [Fact]
    public void ToStringNamesTheSize()
    {
        Assert.Equal("character tokenizer, 2 symbols", Tokenizer.FromText("ab").ToString());
    }
}
