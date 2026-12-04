using Godot;
using Racing.Core.Racing;
using Racing.Core.Tracks;
using Racing.Game.Racing;
using Racing.Game.Tracks;
using Racing.Game.Vehicles;

namespace Racing.Game.Training;

internal sealed class EpisodeScore
{
    private readonly Dictionary<ulong, (double First, double Last, float Peak)> contacts = [];
    private readonly Dictionary<ulong, float> hits = [];
    private readonly Queue<(double Time, float Along)> motion = new();
    private readonly VehicleHandle car;
    private readonly string task;
    private readonly double limit;
    private readonly int participants;
    private bool followed = true;
    private float overturned, beyond, aheadSeconds;
    public readonly float Goal;
    public double TimeLeft(double time) => Math.Clamp(1 - time / limit, 0, 1);
    public string End { get; private set; } = "";
    public bool Success => End == "complete";
    public float[] Parts { get; } = new float[7];
    public float Metres { get; private set; }
    public float Offtrack { get; private set; }
    public int Contacts { get; private set; }
    public int MajorContacts { get; private set; }
    public bool CleanPass { get; private set; }
    public bool Skill => task is "slow_corner" or "pass_straight" or "pass_bend" or "follow" or "side_by_side" or "obstacle" or "recovery";

    public EpisodeScore(VehicleHandle car, string task, int count, float goal, double limit)
    {
        this.car = car;
        this.task = task;
        this.limit = limit;
        participants = count;
        Goal = goal;
        motion.Enqueue((0, 0));
    }

    public void Begin() => Array.Clear(Parts);

    public void ScoreActionChange(Vector2 action, Vector2 previous)
    {
        Parts[4] = -0.002f * action.DistanceSquaredTo(previous);
    }

    private void ContactCosts(double now, float dt)
    {
        var state = PhysicsServer3D.BodyGetDirectState(car.Body.GetRid());
        hits.Clear();
        for (int i = 0; i < state.GetContactCount(); i++)
        {
            ulong id = state.GetContactColliderId(i);
            var normal = state.GetContactLocalNormal(i);
            float severity = Math.Abs(state.GetContactImpulse(i).Dot(normal)) / car.Body.Mass;
            hits[id] = hits.GetValueOrDefault(id) + severity;
        }
        foreach (var (id, impulse) in hits)
        {
            if (!contacts.TryGetValue(id, out var span) || now - span.Last >= 0.2)
            {
                Contacts++;
                Parts[3] -= 0.25f;
                span = (now, now, 0);
            }
            else if (now - span.First >= 0.2 && GodotObject.InstanceFromId(id) is StaticBody3D wall && wall.IsInGroup("Wall"))
                Parts[3] -= 0.5f * dt;
            float peak = Math.Max(span.Peak, Math.Min(impulse / 3, 1));
            Parts[3] -= 2 * (peak - span.Peak);
            if (span.Peak < 1 && peak == 1) MajorContacts++;
            contacts[id] = (span.First, now, peak);
        }
        foreach (ulong id in contacts.Keys.Where(id => !hits.ContainsKey(id) && now - contacts[id].Last >= 0.2).ToArray())
            contacts.Remove(id);
    }

    public void Tick(LoopTrack track, RaceRules rules, TrafficCar[] field, int validBefore,
        bool alreadyFinished, bool outside, RouteProgress route, float dt)
    {
        var p = rules.Get(car.Id);
        if (alreadyFinished)
        {
            Parts[4] = 0;
            SettleRace(rules, p);
            return;
        }
        var own = field[0];
        float unwrapped = route.Travel;
        bool segmentLegal = route.StayedLegal;
        Parts[0] += route.Fresh / 100;
        Metres += route.Fresh;
        if (task == "follow")
            followed &= track.SignedDistance(own.Track.Along, field[1].Track.Along) > 0;
        Offtrack += outside ? dt : 0;
        Parts[1] -= 0.01f * dt;
        if (outside) Parts[2] -= 0.25f * dt;
        ContactCosts(rules.Elapsed, dt);
        if (!Skill) Parts[5] += 2 * (p.ValidLaps - validBefore);
        if (p.Finished && !Skill)
        {
            SettleRace(rules, p);
            return;
        }
        if (participants > 1 && task is "pass_straight" or "pass_bend" or "obstacle")
        {
            float lead = track.SignedDistance(field[1].Track.Along, own.Track.Along);
            aheadSeconds = lead > own.HalfLength + field[1].HalfLength + 1 ? aheadSeconds + dt : 0;
            CleanPass |= aheadSeconds >= 3 && segmentLegal && Contacts == 0;
        }

        overturned = car.Body.GlobalBasis.Y.Y < 0.2f ? overturned + dt : 0;
        float maxOffset = Math.Max(2 * track.Width, 30);
        var center = TrackCoordinates.ToGodot(track.PointAt(own.Track.Along));
        beyond = car.Body.GlobalPosition.DistanceSquaredTo(center) > maxOffset * maxOffset ? beyond + dt : 0;
        motion.Enqueue((rules.Elapsed, unwrapped));
        while (motion.Count > 1 && rules.Elapsed - motion.Peek().Time > 8 + dt) motion.Dequeue();
        if (overturned >= 1) End = "rollover";
        else if (beyond >= 2) End = "out_of_bounds";
        else if (rules.Elapsed >= 8 && task != "follow" && Math.Abs(unwrapped - motion.Peek().Along) < 1
                 && car.Body.LinearVelocity.Length() < 0.5f) End = "stuck";
        else if (Skill && unwrapped >= Goal)
        {
            bool success = segmentLegal && task switch
            {
                "pass_straight" or "pass_bend" or "obstacle" => CleanPass,
                "follow" => followed && Contacts == 0 && track.SignedDistance(own.Track.Along, field[1].Track.Along) is > 0 and < 35,
                "side_by_side" or "slow_corner" => Contacts == 0,
                "recovery" => Math.Abs(own.Track.Lateral) < track.Width / 3,
                _ => true
            };
            End = success ? "complete" : "failed_skill";
            if (success) Parts[5] += 2;
        }
        else if (rules.Elapsed >= limit) End = "deadline";
        if (End.Length > 0 && !Success) Parts[6] = -8;
    }

    private void SettleRace(RaceRules rules, RacerProgress progress)
    {
        if (!rules.CanFinalize(car.Id)) return;
        End = progress.ValidLaps == progress.LapCount - 1 ? "complete" : "invalid_finish";
        if (!Success) Parts[6] = -8;
        else if (participants > 1)
            Parts[5] += 2f * (participants - rules.PositionOf(car.Id)) / (participants - 1);
    }
}
