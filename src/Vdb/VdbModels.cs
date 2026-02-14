namespace Vdb;

public enum VdbMetric
{
    Cosine = 0,
    Euclidean = 1,
    DotProduct = 2
}

public struct VdbVector
{
    public ReadOnlyMemory<float> Data { get; init; }
    public string? Id { get; init; }
    public object? Metadata { get; init; }
}

public struct VdbResult
{
    public int Index { get; init; }
    public float Distance { get; init; }
    public string? Id { get; init; }
    public object? Metadata { get; init; }
}
