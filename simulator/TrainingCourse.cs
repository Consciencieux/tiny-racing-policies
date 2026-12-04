using System.Text.Json;
using Godot;
using Racing.Core.Tracks;
using Racing.Game.Tracks;
using static Racing.Game.Tracks.TrackCoordinates;

namespace Racing.Game.Training;

internal static class TrainingCourse
{
    public static LoopTrack Load(Node parent, string split, string id, bool vision)
    {
        using var definitions = JsonDocument.Parse(Godot.FileAccess.GetFileAsString("res://training/courses.json"));
        var spec = definitions.RootElement.GetProperty(split).GetProperty(id);
        if (spec.ValueKind == JsonValueKind.Null)
        {
            var circuit = CircuitDefinition.All.Single(c => c.Id == id);
            var node = GD.Load<PackedScene>(circuit.ScenePath).Instantiate<RaceCircuit>();
            parent.AddChild(node);
            return node.Track;
        }

        float width = spec[0].GetSingle();
        var anchors = spec[1].EnumerateArray().Select(p => new Vector3(p[0].GetSingle(), 0, p[1].GetSingle())).ToArray();
        var points = new List<Vector3>();
        int n = anchors.Length;
        for (int i = 0; i < n; i++)
        {
            var end = anchors[(i + 1) % n];
            int samples = (int)Math.Ceiling(anchors[i].DistanceTo(end) / 4);
            for (int j = 0; j < samples; j++)
                points.Add(anchors[i].CubicInterpolate(end, anchors[(i + n - 1) % n],
                    anchors[(i + 2) % n], (float)j / samples));
        }
        var track = new LoopTrack(points.Select(ToNumerics), width);
        var edges = points.Select((p, i) => {
            var offset = ToGodot(track.DirectionAt(track.DistanceAt(i))).Cross(Vector3.Up).Normalized() * width / 2;
            return (Left: p - offset, Right: p + offset);
        }).ToArray();
        var vertices = new List<Vector3>();
        for (int i = 0; i < edges.Length; i++)
        {
            var a = edges[i];
            var b = edges[(i + 1) % edges.Length];
            vertices.AddRange([a.Left, b.Left, a.Right, a.Right, b.Left, b.Right]);
        }
        var road = new ConcavePolygonShape3D { Data = vertices.ToArray(), BackfaceCollision = true };
        AddGround(parent, road, "Road", Vector3.Zero);
        AddGround(parent, new BoxShape3D { Size = new Vector3(3000, 1, 3000) }, "Grass", new Vector3(0, -0.56f, 0));
        if (vision)
        {
            var mesh = new ImmediateMesh();
            mesh.SurfaceBegin(Mesh.PrimitiveType.Triangles);
            foreach (var vertex in vertices) mesh.SurfaceAddVertex(vertex);
            mesh.SurfaceEnd();
            AddVisual(parent, mesh, Colors.DimGray, Vector3.Zero);
            AddVisual(parent, new PlaneMesh { Size = new Vector2(3000, 3000) }, Colors.DarkOliveGreen, Vector3.Down * 0.06f);
            parent.AddChild(new DirectionalLight3D { RotationDegrees = new Vector3(-55, 25, 0) });
        }
        return track;
    }

    private static void AddVisual(Node parent, Mesh mesh, Color color, Vector3 position)
    {
        var material = new StandardMaterial3D { AlbedoColor = color, ShadingMode = BaseMaterial3D.ShadingModeEnum.Unshaded,
            CullMode = BaseMaterial3D.CullModeEnum.Disabled };
        parent.AddChild(new MeshInstance3D { Mesh = mesh, MaterialOverride = material, Position = position });
    }

    private static void AddGround(Node parent, Shape3D shape, string surface, Vector3 position)
    {
        var body = new StaticBody3D { Position = position, CollisionLayer = 1, CollisionMask = 0 };
        body.AddToGroup(surface);
        if (surface == "Road") body.AddToGroup("LegalSurface");
        body.AddChild(new CollisionShape3D { Shape = shape });
        parent.AddChild(body);
    }
}
