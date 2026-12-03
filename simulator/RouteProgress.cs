using Godot;
using Racing.Core.Tracks;

namespace Racing.Game.Training;

internal sealed class RouteProgress(float along, Vector3 position, bool legal)
{
    private float previousAlong = along, highWater;
    private Vector3 previousPosition = position;
    private bool wasLegal = legal;
    public float Travel { get; private set; }
    public float Behind => Math.Max(0, highWater - Travel);
    public float Fresh { get; private set; }
    public bool StayedLegal { get; private set; } = legal;

    public void Advance(LoopTrack track, float alongNow, Vector3 positionNow, bool legalNow, float dt)
    {
        float displacement = positionNow.DistanceTo(previousPosition);
        float delta = track.SignedDistance(previousAlong, alongNow);
        if (!float.IsFinite(delta) || !positionNow.IsFinite() || Math.Abs(delta) > 4 + displacement * 3
                || displacement > 3 + 150 * dt)
            throw new InvalidDataException("Discontinuous vehicle motion or route projection");
        Travel += delta;
        Fresh = legalNow && wasLegal ? Math.Max(0, Travel - highWater) : 0;
        highWater = Math.Max(highWater, Travel);
        wasLegal = legalNow;
        StayedLegal &= legalNow;
        previousAlong = alongNow;
        previousPosition = positionNow;
    }
}
