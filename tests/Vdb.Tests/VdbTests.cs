using Xunit;
using Vdb;
using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Collections.Generic;

namespace Vdb.Tests;

public class VdbTests
{
    [Fact]
    public void TestAddAndGetVector()
    {
        using var db = new VdbDatabase(3, VdbMetric.Euclidean);
        float[] data = { 1.0f, 2.0f, 3.0f };
        db.AddVector(data, "vec1", "meta");

        Assert.Equal(1, db.Count);

        var vec = db.GetVector(0);
        Assert.Equal(data, vec.Data.ToArray());
        Assert.Equal("vec1", vec.Id);
        Assert.Equal("meta", vec.Metadata);
    }

    [Fact]
    public void TestRemoveVector()
    {
        using var db = new VdbDatabase(2, VdbMetric.Euclidean);
        db.AddVector(new float[] { 1, 2 }, "v1");
        db.AddVector(new float[] { 3, 4 }, "v2");

        Assert.Equal(2, db.Count);
        db.RemoveVector(0);
        Assert.Equal(1, db.Count);

        var vec = db.GetVector(0);
        Assert.Equal("v2", vec.Id);
    }

    [Fact]
    public void TestSearchCosine()
    {
        using var db = new VdbDatabase(2, VdbMetric.Cosine);
        db.AddVector(new float[] { 1, 0 }, "x-axis");
        db.AddVector(new float[] { 0, 1 }, "y-axis");

        // Query close to x-axis
        var results = db.Search(new float[] { 0.9f, 0.1f }, 2);

        Assert.Equal(2, results.Count);
        Assert.Equal("x-axis", results[0].Id);
        Assert.Equal("y-axis", results[1].Id);
    }

    [Fact]
    public void TestSearchEuclidean()
    {
        using var db = new VdbDatabase(2, VdbMetric.Euclidean);
        db.AddVector(new float[] { 0, 0 }, "origin");
        db.AddVector(new float[] { 10, 10 }, "far");

        var results = db.Search(new float[] { 1, 1 }, 2);

        Assert.Equal("origin", results[0].Id);
        Assert.Equal("far", results[1].Id);
    }

    [Fact]
    public void TestSearchDotProduct()
    {
        using var db = new VdbDatabase(2, VdbMetric.DotProduct);
        db.AddVector(new float[] { 1, 0 }, "v1"); // dot(v1, q) = 1*1 + 0*0 = 1. Distance = -1
        db.AddVector(new float[] { -1, 0 }, "v2"); // dot(v2, q) = -1*1 + 0*0 = -1. Distance = 1

        var results = db.Search(new float[] { 1, 0 }, 2);

        // Larger dot product means smaller distance (more similar)
        Assert.Equal("v1", results[0].Id);
        Assert.Equal(-1.0f, results[0].Distance);
        Assert.Equal("v2", results[1].Id);
        Assert.Equal(1.0f, results[1].Distance);
    }

    [Fact]
    public void TestSaveAndLoad()
    {
        string filename = "test.vdb";
        try
        {
            using (var db = new VdbDatabase(3, VdbMetric.Euclidean))
            {
                db.AddVector(new float[] { 1, 2, 3 }, "vec1");
                db.AddVector(new float[] { 4, 5, 6 }, "vec2");
                db.Save(filename);
            }

            using (var loadedDb = VdbDatabase.Load(filename))
            {
                Assert.Equal(2, loadedDb.Count);
                Assert.Equal(3, loadedDb.Dimensions);
                Assert.Equal(VdbMetric.Euclidean, loadedDb.Metric);

                var vec1 = loadedDb.GetVector(0);
                Assert.Equal("vec1", vec1.Id);
                Assert.Equal(new float[] { 1, 2, 3 }, vec1.Data.ToArray());

                var vec2 = loadedDb.GetVector(1);
                Assert.Equal("vec2", vec2.Id);
                Assert.Equal(new float[] { 4, 5, 6 }, vec2.Data.ToArray());
            }
        }
        finally
        {
            if (File.Exists(filename))
                File.Delete(filename);
        }
    }

    [Fact]
    public void TestConcurrency()
    {
        using var db = new VdbDatabase(128, VdbMetric.Cosine);
        int numThreads = 10;
        int vectorsPerThread = 100;

        Parallel.For(0, numThreads, t =>
        {
            var rnd = new Random(t);
            for (int i = 0; i < vectorsPerThread; i++)
            {
                float[] vec = new float[128];
                for (int j = 0; j < 128; j++) vec[j] = (float)rnd.NextDouble();
                db.AddVector(vec, $"{t}-{i}");
            }
        });

        Assert.Equal(numThreads * vectorsPerThread, db.Count);

        // Concurrent search
        Parallel.For(0, numThreads, t =>
        {
            var rnd = new Random(t);
            float[] query = new float[128];
            for (int j = 0; j < 128; j++) query[j] = (float)rnd.NextDouble();

            var results = db.Search(query, 5);
            Assert.NotEmpty(results);
        });
    }
}
