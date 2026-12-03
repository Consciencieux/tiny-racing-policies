using Godot;

namespace Racing.Game.Training;

// RaceRules owns unwrapped race distance. Only physically plausible, legal new metres earn reward.
internal sealed class RouteProgress(double start, Vector3 position, bool legal)
{
    private Vector3 previousPosition = position;
    private float highWater;
    private bool wasLegal = legal;
    public float Travel { get; private set; }
    public float Behind => Math.Max(0, highWater - Travel);
    public float Fresh { get; private set; }
    public bool StayedLegal { get; private set; } = legal;

    public void Advance(double distance, Vector3 positionNow, bool legalNow, float dt)
    {
        float displacement = positionNow.DistanceTo(previousPosition);
        float travel = (float)(distance - start);
        if (!float.IsFinite(travel) || !positionNow.IsFinite() || displacement > 3 + 150 * dt)
            throw new InvalidDataException("Discontinuous vehicle motion");
        bool continuous = Math.Abs(travel - Travel) <= 4 + 3 * displacement;
        Travel = travel;
        Fresh = continuous && legalNow && wasLegal ? Math.Max(0, Travel - highWater) : 0;
        highWater = Math.Max(highWater, Travel);
        wasLegal = legalNow && continuous;
        StayedLegal &= legalNow && continuous;
        previousPosition = positionNow;
    }
}
