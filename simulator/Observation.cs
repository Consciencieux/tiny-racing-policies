using System.Text.Json;
using Godot;
using Racing.Core.Tracks;
using Racing.Game.Racing;
using Racing.Game.Vehicles;
using static Racing.Game.Tracks.TrackCoordinates;

namespace Racing.Game.Training;

internal sealed class Observation
{
    private static readonly JsonElement Spec = JsonDocument.Parse(Godot.FileAccess.GetFileAsString(
        "res://training/observation.json")).RootElement;
    public static readonly int Repeat = Spec.GetProperty("action_repeat").GetInt32();
    public static readonly int Hz = Spec.GetProperty("physics_hz").GetInt32();
    public static readonly float[] ResidualScale = Numbers("residual_scale");
    private static readonly float[] Lookahead = Numbers("lookahead_metres");
    private static readonly float Clip = Spec.GetProperty("clip").GetSingle();
    private static readonly float Range = Spec.GetProperty("sensor_range").GetSingle();
    private static readonly Dictionary<string, JsonElement[]> Groups = Spec.GetProperty("groups")
        .EnumerateObject().ToDictionary(p => p.Name, p => p.Value.EnumerateArray().Select(x => x[1]).ToArray());

    private static float[] Numbers(string name) => Spec.GetProperty(name).EnumerateArray().Select(x => x.GetSingle()).ToArray();

    private readonly VehicleHandle car;
    private readonly RayCast3D[] wheels;
    private readonly int[] slots;
    private readonly Queue<float[]> history = new();
    private readonly int historyLength = Spec.GetProperty("history").GetInt32();
    private readonly float halfWidth, redline, topGear, mechanicalAngle;
    private Vector3 previousVelocity;

    public Observation(VehicleHandle car, LoopTrack track, int[] slots)
    {
        this.car = car;
        this.slots = slots;
        halfWidth = track.Width / 2;
        mechanicalAngle = car.Body.Get("max_steering_angle").AsSingle();
        redline = car.Body.Get("max_rpm").AsSingle();
        topGear = car.Body.Get("gear_ratios").AsGodotArray().Count;
        wheels = new[] { "WheelFrontLeft", "WheelFrontRight", "WheelRearLeft", "WheelRearRight" }
            .Select(name => car.Body.GetNode<RayCast3D>(name)).ToArray();
    }

    private float[] Scale(string group, params float[] values)
    {
        var scales = Groups[group];
        if (scales.Length != values.Length) throw new InvalidDataException(group);
        for (int i = 0; i < values.Length; i++)
        {
            var value = values[i];
            if (!float.IsFinite(value)) throw new InvalidDataException($"Non-finite {group}[{i}]");
            var s = scales[i];
            values[i] = s.ValueKind == JsonValueKind.Number ? value / s.GetSingle() : s.GetString() switch
            {
                "max_angle" => value / mechanicalAngle, "half_width" => value / halfWidth,
                "redline" => value / redline, "top_gear" => value / topGear,
                "tanh_error_100" => MathF.Tanh(value / 100), _ => throw new InvalidDataException(s.ToString())
            };
            values[i] = Math.Clamp(values[i], -Clip, Clip);
        }
        return values;
    }

    private static Vector2 Heading(Vector3 direction)
    {
        var heading = new Vector2(direction.X, -direction.Z);
        return heading.Normalized();
    }

    private float Slip(int first, int count, bool longitudinal)
    {
        float sum = 0;
        int grounded = 0;
        foreach (var wheel in wheels.AsSpan(first, count))
        {
            if (!wheel.IsColliding()) continue;
            var slip = wheel.Get("slip_vector").AsVector2();
            sum += longitudinal ? slip.Y : -slip.X;
            grounded++;
        }
        return grounded > 0 ? sum / grounded : 0;
    }

    public float[] Encode(LoopTrack track, VehicleHandle[] cars, TrafficCar[] field, int index,
        int target, float kind, float timeLeft, float distanceLeft, float behind, Vector2 last,
        int elapsedTicks, ComputerDriver? expert, Vector2 baseAction)
    {
        var body = car.Body;
        var inverse = body.GlobalBasis.Inverse();
        var velocity = inverse * body.LinearVelocity;
        var angular = inverse * body.AngularVelocity;
        var accel = elapsedTicks == 0 ? Vector3.Zero : inverse * (body.LinearVelocity - previousVelocity) * Hz / elapsedTicks;
        previousVelocity = body.LinearVelocity;
        var own = field[index].Track;
        var tangent = Heading(inverse * ToGodot(track.DirectionAt(own.Along)));
        var state = car.ReadState();
        var ego = Scale("ego", -velocity.Z, velocity.X, velocity.Y, angular.Y, angular.X, -angular.Z,
            -(wheels[0].Rotation.Y + wheels[1].Rotation.Y) / 2, state.EngineRpm, state.Gear,
            body.GlobalRotation.Z, body.GlobalRotation.X, tangent.X, tangent.Y, own.Lateral,
            halfWidth + own.Lateral - field[index].HalfWidth, halfWidth - own.Lateral - field[index].HalfWidth,
            wheels.Count(w => w.IsColliding()) / 4f, Slip(0, 2, false), Slip(2, 2, false),
            Slip(0, 4, true), last.X, last.Y, -accel.Z, accel.X);
        history.Enqueue(ego);
        while (history.Count < historyLength) history.Enqueue(ego);
        if (history.Count > historyLength) history.Dequeue();
        var obs = history.Reverse().SelectMany(frame => frame).ToList();
        foreach (float look in Lookahead)
        {
            var local = inverse * (ToGodot(track.PointAt(own.Along + look)) - body.GlobalPosition);
            var heading = Heading(inverse * ToGodot(track.DirectionAt(own.Along + look)));
            obs.AddRange(Scale("road", local.X, local.Y, -local.Z, track.Width, heading.X, heading.Y));
        }
        foreach (int otherIndex in slots)
        {
            if (otherIndex < 0 || body.GlobalPosition.DistanceTo(cars[otherIndex].Body.GlobalPosition) > Range)
            {
                obs.AddRange(new float[Groups["opponent"].Length]);
                continue;
            }
            var other = cars[otherIndex];
            var pos = inverse * (other.Body.GlobalPosition - body.GlobalPosition);
            var vel = inverse * (other.Body.LinearVelocity - body.LinearVelocity);
            var heading = Heading(inverse * -other.Body.GlobalBasis.Z);
            obs.AddRange(Scale("opponent", 1, otherIndex == target ? 1 : 0, pos.X, -pos.Z, pos.Y,
                vel.X, -vel.Z, heading.X, heading.Y, other.HalfSize.Z, other.HalfSize.X,
                track.SignedDistance(own.Along, field[otherIndex].Track.Along)));
        }
        obs.AddRange(Scale("task", kind, timeLeft, distanceLeft, behind));
        if (expert is not null)
        {
            var hint = expert.Hint;
            obs.AddRange(Scale("expert", baseAction.X, baseAction.Y, hint.Offset, hint.Rate, hint.Error,
                hint.Target, expert.TargetSpeed, 1));
        }
        return obs.ToArray();
    }
}
