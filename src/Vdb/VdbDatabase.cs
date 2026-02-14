using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics.Tensors;
using System.Threading;
using System.IO;

namespace Vdb;

public class VdbDatabase : IDisposable
{
    private readonly List<VdbVector> _vectors;
    private readonly ReaderWriterLockSlim _lock;
    private readonly VdbMetric _metric;
    private readonly int _dimensions;

    public int Count
    {
        get
        {
            _lock.EnterReadLock();
            try
            {
                return _vectors.Count;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }
    }

    public int Dimensions => _dimensions;
    public VdbMetric Metric => _metric;

    public VdbDatabase(int dimensions, VdbMetric metric)
    {
        if (dimensions <= 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), "Dimensions must be greater than 0");

        _dimensions = dimensions;
        _metric = metric;
        _vectors = new List<VdbVector>();
        _lock = new ReaderWriterLockSlim();
    }

    public void AddVector(ReadOnlyMemory<float> data, string? id = null, object? metadata = null)
    {
        if (data.Length != _dimensions)
            throw new ArgumentException($"Vector dimensions must be {_dimensions}", nameof(data));

        _lock.EnterWriteLock();
        try
        {
            // Create a copy of the data to ensure ownership
            float[] dataCopy = data.ToArray();
            _vectors.Add(new VdbVector { Data = dataCopy, Id = id, Metadata = metadata });
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }

    public void RemoveVector(int index)
    {
        _lock.EnterWriteLock();
        try
        {
            if (index < 0 || index >= _vectors.Count)
                throw new ArgumentOutOfRangeException(nameof(index));

            _vectors.RemoveAt(index);
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }

    public VdbVector GetVector(int index)
    {
        _lock.EnterReadLock();
        try
        {
             if (index < 0 || index >= _vectors.Count)
                throw new ArgumentOutOfRangeException(nameof(index));

             return _vectors[index];
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    public List<VdbResult> Search(ReadOnlyMemory<float> query, int k)
    {
        if (query.Length != _dimensions)
            throw new ArgumentException($"Query dimensions must be {_dimensions}", nameof(query));

        if (k <= 0)
             throw new ArgumentOutOfRangeException(nameof(k), "k must be greater than 0");

        _lock.EnterReadLock();
        try
        {
            if (_vectors.Count == 0)
                return new List<VdbResult>();

            int count = _vectors.Count;
            var results = new VdbResult[count];
            var querySpan = query.Span;

            for (int i = 0; i < count; i++)
            {
                var vectorSpan = _vectors[i].Data.Span;
                float distance = 0f;

                switch (_metric)
                {
                    case VdbMetric.Cosine:
                        // Cosine distance = 1 - CosineSimilarity
                        distance = 1.0f - TensorPrimitives.CosineSimilarity(querySpan, vectorSpan);
                        break;
                    case VdbMetric.Euclidean:
                        distance = TensorPrimitives.Distance(querySpan, vectorSpan);
                        break;
                    case VdbMetric.DotProduct:
                        // Negative dot product to align with "smaller is closer" for sorting
                        distance = -TensorPrimitives.Dot(querySpan, vectorSpan);
                        break;
                }

                results[i] = new VdbResult
                {
                    Index = i,
                    Distance = distance,
                    Id = _vectors[i].Id,
                    Metadata = _vectors[i].Metadata
                };
            }

            // Sort by distance (ascending)
            Array.Sort(results, (a, b) => a.Distance.CompareTo(b.Distance));

            return results.Take(Math.Min(k, count)).ToList();
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    public void Save(string filename)
    {
        _lock.EnterReadLock();
        try
        {
            using var fs = new FileStream(filename, FileMode.Create, FileAccess.Write);
            using var writer = new BinaryWriter(fs);

            // Magic
            writer.Write((uint)0x56444230);

            // Dimensions (size_t, 8 bytes)
            writer.Write((ulong)_dimensions);

            // Count (size_t, 8 bytes)
            writer.Write((ulong)_vectors.Count);

            // Metric (int, 4 bytes)
            writer.Write((int)_metric);

            foreach (var vec in _vectors)
            {
                // Data
                var span = vec.Data.Span;
                for (int i = 0; i < span.Length; i++)
                {
                    writer.Write(span[i]);
                }

                // ID
                if (vec.Id != null)
                {
                    byte[] idBytes = System.Text.Encoding.UTF8.GetBytes(vec.Id);
                    writer.Write((uint)idBytes.Length);
                    writer.Write(idBytes);
                }
                else
                {
                    writer.Write((uint)0);
                }
            }
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    public static VdbDatabase Load(string filename)
    {
        using var fs = new FileStream(filename, FileMode.Open, FileAccess.Read);
        using var reader = new BinaryReader(fs);

        uint magic = reader.ReadUInt32();
        if (magic != 0x56444230)
            throw new InvalidDataException("Invalid magic number");

        ulong dimensions = reader.ReadUInt64();
        ulong count = reader.ReadUInt64();
        int metricVal = reader.ReadInt32();

        var db = new VdbDatabase((int)dimensions, (VdbMetric)metricVal);

        for (ulong i = 0; i < count; i++)
        {
            float[] data = new float[dimensions];
            // Read floats directly using bytes to span for performance if possible, but BinaryReader is simple
            for (ulong j = 0; j < dimensions; j++)
            {
                data[j] = reader.ReadSingle();
            }

            uint idLen = reader.ReadUInt32();
            string? id = null;
            if (idLen > 0)
            {
                byte[] idBytes = reader.ReadBytes((int)idLen);
                id = System.Text.Encoding.UTF8.GetString(idBytes);
            }

            db.AddVector(data, id);
        }

        return db;
    }

    public void Dispose()
    {
        _lock.Dispose();
    }
}
