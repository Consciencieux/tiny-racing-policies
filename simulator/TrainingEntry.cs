using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using Godot;
using Racing.Core.AI;
using Racing.Core.Driving;
using Racing.Core.Racing;
using Racing.Core.Tracks;
using Racing.Game.Racing;
using Racing.Game.Controls;
using Racing.Game.Vehicles;
using static Racing.Game.Tracks.TrackCoordinates;

namespace Racing.Game.Training;

public partial class TrainingEntry : Node3D
{
    private TcpClient socket = null!;
    private StreamReader input = null!;
    private StreamWriter output = null!;
    private Node3D? course, grid;
    private string courseKey = "", task = "";
    private LoopTrack geometry = null!, track = null!;
    private bool learnerOutside;
    private RaceRules rules = null!;
    private EpisodeScore score = null!;
    private VehicleHandle[] cars = [];
    private TrafficCar[] field = [];
    private ComputerDriver[] drivers = [];
    private Observation[] encoders = [];
    private Vector2[] bases = [], actions = [];
    private string[] controls = [];
    private PlayerDrivingInput[] inputs = [];
    private DriverCommand[] commands = [];
    private static readonly Color[] Paint = [new("e8a42b"), new("d54e43"), new("4b8ac1"), new("e1e4e1"),
        new("8caa6b"), new("615778"), new("d68152"), new("b0b5b5")];
    private bool keyboard, vision, fixedOpponents;
    private readonly Dictionary<int, (DriverView View, ChaseCamera Chase)> cameras = [];
    private Vector2 previousCommand;
    private int warmup, ticks, laps, approachTicks = -1;
    private bool rolling, retryingApproach;
    private JsonElement rollingScene;
    private int[] cornerEntries = [];
    private float limit, goal;
    private bool active, waitingForReset = true;
    private RouteProgress[] routes = [];

    public override void _Ready()
    {
        try
        {
            ProcessPhysicsPriority = -100;
            if (Engine.PhysicsTicksPerSecond != Observation.Hz) throw new InvalidDataException("Expected 120 Hz physics");
            var args = OS.GetCmdlineUserArgs();
            int port = int.Parse(args[0]);
            vision = args.Contains("vision");
            socket = new TcpClient("127.0.0.1", port) { NoDelay = true };
            input = new StreamReader(socket.GetStream(), Encoding.UTF8);
            output = new StreamWriter(socket.GetStream(), new UTF8Encoding(false)) { AutoFlush = true };
            Send(new { ready = true, vision, timed_trials = true, physics_hz = Observation.Hz, repeat = Observation.Repeat });
        }
        catch (Exception e) { Fail(e); }
    }

    private void Send(object reply) => output.WriteLine(JsonSerializer.Serialize(reply));

    private void Fail(Exception e)
    {
        GD.PushError(e.ToString());
        try { if (output != null) Send(new { error = e.Message }); } catch (IOException) { }
        SetPhysicsProcess(false);
        GetTree().Quit(1);
    }

    public override void _PhysicsProcess(double delta)
    {
        try
        {
            if (Math.Abs(delta - 1.0 / Observation.Hz) > 1e-7) throw new InvalidDataException("Physics timestep changed");
            if (warmup > 0)
            {
                if (--warmup > 0) return;
                Refresh(establish: true);
                if (rolling)
                {
                    approachTicks = 0;
                    DriveApproach();
                    return;
                }
                BeginEpisode();
            }
            else if (approachTicks >= 0)
            {
                var car = cars[0];
                var projection = track.Project(ToNumerics(car.Body.GlobalPosition), field[0].Track.Segment);
                field[0] = TrafficCar.Observe(track, car, projection);
                if (track.SignedDistance(projection.Along, 0) > 4 && approachTicks < 20 * Observation.Hz)
                {
                    DriveApproach();
                    return;
                }
                if (approachTicks >= 20 * Observation.Hz || field[0].Speed < 5 || projection.Along < track.Length / 2
                    || Math.Abs(projection.Lateral) >= track.Width / 2 || car.TouchesWall())
                {
                    if (retryingApproach)
                        throw new InvalidOperationException("No clean rolling handover on " + courseKey);
                    ResetEpisode(rollingScene, retryApproach: true);
                    return;
                }
                Refresh(establish: true);
                BeginEpisode();
            }
            else if (active)
            {
                var progress = rules.Get(cars[0].Id);
                int validBefore = progress.ValidLaps;
                bool alreadyFinished = progress.Finished;
                rules.Advance(delta);
                Refresh(establish: false);
                score.Tick(track, rules, field, validBefore, alreadyFinished, learnerOutside, routes[0], (float)delta);
                ticks++;
                if (ticks < Observation.Repeat && score.End.Length == 0)
                {
                    ApplyHeldInputs();
                    return;
                }
                active = false;
                waitingForReset = score.End.Length != 0;
                Reply(reset: false);
            }

            string? line = input.ReadLine();
            if (line == null) { SetPhysicsProcess(false); GetTree().Quit(); return; }
            using var document = JsonDocument.Parse(line);
            var cmd = document.RootElement;
            switch (cmd.GetProperty("op").GetString())
            {
                case "reset":
                    ResetEpisode(cmd.GetProperty("scenario").Clone());
                    break;
                case "step" when !waitingForReset:
                    Apply(cmd.GetProperty("actions"));
                    break;
                default: throw new InvalidDataException("Expected a reset or a live episode step");
            }
        }
        catch (Exception e) { Fail(e); }
    }

    private void DriveApproach()
    {
        if (approachTicks % Observation.Repeat == 0)
        {
            var target = drivers[0].Drive(track, cars[0], field, 0, (float)Observation.Repeat / Observation.Hz, false);
            actions[0] = ExpertInput(0, target.Clamped());
        }
        ApplyHeldInputs();
        approachTicks++;
    }

    private void BeginEpisode()
    {
        approachTicks = -1;
        score = new EpisodeScore(cars[0], task, cars.Length, goal, limit);
        Reply(reset: true);
    }

    // Use the game's existing centerline curvature. Separate peaks so each slot denotes a distinct corner.
    private static int[] CornerEntries(LoopTrack course)
    {
        var peaks = new List<float>();
        var nodes = Enumerable.Range(0, course.Count).ToArray();
        float Bend(int i)
        {
            float s = course.DistanceAt(i);
            return Math.Abs(course.CurvatureAt(s - 6).Curvature) + Math.Abs(course.CurvatureAt(s).Curvature)
                + Math.Abs(course.CurvatureAt(s + 6).Curvature);
        }
        foreach (int node in nodes.OrderByDescending(Bend))
        {
            float s = course.DistanceAt(node);
            if (peaks.Any(p => Math.Abs(course.SignedDistance(p, s)) < Math.Min(100, course.Length / 8))) continue;
            peaks.Add(s);
            if (peaks.Count == 3) break;
        }
        return peaks.Select(apex => nodes.MinBy(i =>
            Math.Abs(course.SignedDistance(course.DistanceAt(i), apex - 45)))).ToArray();
    }

    private void ResetEpisode(JsonElement spec, bool retryApproach = false)
    {
        if (grid != null) { RemoveChild(grid); grid.Free(); }
        cameras.Clear();
        string id = spec.GetProperty("track").GetString()!;
        string split = spec.GetProperty("split").GetString()!;
        if (courseKey != split + "/" + id)
        {
            if (course != null) { RemoveChild(course); course.Free(); }
            course = new Node3D();
            AddChild(course);
            geometry = TrainingCourse.Load(course, split, id, vision);
            cornerEntries = CornerEntries(geometry);
            courseKey = split + "/" + id;
        }
        // Rotate the start gate along the same closed geometry for local starts.
        int origin = (int)(spec.GetProperty("origin").GetDouble() * geometry.Count);
        task = spec.GetProperty("task").GetString()!;
        rolling = spec.GetProperty("start").GetString() == "rolling";
        retryingApproach = retryApproach;
        if (rolling) rollingScene = spec;
        approachTicks = -1;
        if (task == "slow_corner") origin = cornerEntries[spec.GetProperty("corner_slot").GetInt32()];
        if (task is "pass_bend" or "pass_straight")
        {
            // The pass should meet a bend or a straight in the first 80 metres.
            float Turn(int index)
            {
                float distance = geometry.DistanceAt(index);
                var first = ToGodot(geometry.DirectionAt(distance + 10));
                var middle = ToGodot(geometry.DirectionAt(distance + 45));
                var last = ToGodot(geometry.DirectionAt(distance + 80));
                return first.AngleTo(middle) + middle.AngleTo(last);
            }
            var ordered = Enumerable.Range(0, geometry.Count).OrderBy(Turn).ToArray();
            int span = Math.Max(1, ordered.Length / 5);
            origin = ordered[(task == "pass_bend" ? ordered.Length - span : 0) + origin % span];
        }
        track = geometry.WithStartAt(origin);
        laps = spec.GetProperty("laps").GetInt32();
        goal = spec.GetProperty("distance").GetSingle();
        if (goal <= 0) goal = laps * track.Length;
        limit = spec.GetProperty("seconds").GetSingle();
        if (limit <= 0) limit = Math.Max(120, goal / 8);
        fixedOpponents = spec.TryGetProperty("fixed_opponents", out var fixedMode) && fixedMode.GetBoolean();
        keyboard = spec.GetProperty("input_mode").GetString() switch
        {
            "keyboard" => true, "gamepad" => false, _ => throw new InvalidDataException("Unknown input device")
        };
        var entries = spec.GetProperty("grid").EnumerateArray().ToArray();
        var rng = new Random(spec.GetProperty("seed").GetInt32());
        int n = entries.Length;
        if (rolling && (n != 1 || task is not ("flying_lap" or "slow_corner")))
            throw new InvalidDataException("Rolling starts require a solo timed trial");
        grid = new Node3D();
        AddChild(grid);
        inputs = new PlayerDrivingInput[n];
        commands = new DriverCommand[n];
        previousCommand = Vector2.Zero;
        routes = new RouteProgress[n];
        cars = new VehicleHandle[n]; field = new TrafficCar[n]; drivers = new ComputerDriver[n];
        bases = new Vector2[n]; actions = new Vector2[n]; encoders = new Observation[n]; controls = new string[n];
        for (int i = 0; i < n; i++)
        {
            var entry = entries[i];
            float along = entry.GetProperty("along").GetSingle(), lane = entry.GetProperty("lane").GetSingle();
            if (rolling) along = -Math.Min(retryApproach ? 25 : 70, track.Length / 5);
            var forward = ToGodot(track.DirectionAt(along));
            var position = ToGodot(track.PointAt(along)) + forward.Cross(Vector3.Up).Normalized() * lane + Vector3.Up * 0.6f;
            var yaw = entry.GetProperty("yaw").GetSingle();
            var pose = new Transform3D(Basis.LookingAt(forward, Vector3.Up).Rotated(Vector3.Up, yaw), position);
            var color = vision ? Paint[i % Paint.Length] : Colors.White;
            var car = VehicleFactory.Create(grid, $"Car{i}", pose, color, vision && i == 0);
            foreach (var child in car.Body.GetChildren().OfType<AudioStreamPlayer3D>()) child.Free();
            car.SetAssists(true, true, true, true);
            car.ApplyInput(new DriverCommand(0, 0, 1));
            car.Body.MaxContactsReported = 16;
            cars[i] = car;
            inputs[i] = new PlayerDrivingInput();
            controls[i] = entry.GetProperty("control").GetString()!;
            if (vision && (i == 0 || controls[i] == "policy"))
            {
                var view = new DriverView(grid);
                cameras[i] = (view, new ChaseCamera(view.Camera));
            }
            var slots = Enumerable.Repeat(-1, 7).ToArray();
            for (int j = 0, slot = 0; j < n; j++) if (i != j) slots[slot++] = j;
            rng.Shuffle(slots);
            encoders[i] = new Observation(car, track, slots);
        }
        var limits = cars[0].GetRacingLimits("Road", SpeedController.MaxBrake);
        float side = ComputerDriver.SideOffset(track, cars[0]);
        var center = new RacingLine(track, 0, limits);
        var left = new RacingLine(track, -side, limits);
        var right = new RacingLine(track, side, limits);
        for (int i = 0; i < n; i++)
        {
            var e = entries[i];
            drivers[i] = new ComputerDriver(track, center, left, right, limits, e.GetProperty("lane").GetSingle(), manualGears: false)
            {
                ForwardOnly = true, Pace = e.GetProperty("pace").GetSingle(),
                FollowingMargin = e.GetProperty("margin").GetSingle(), LaneRate = e.GetProperty("lane_rate").GetSingle()
            };
        }
        rules = new RaceRules(track, cars.Select(c => c.Id), laps, applyRacePenalties: n > 1);
        // Hold the grid for the release game's three-second countdown before sampling tyre state.
        warmup = 3 * Observation.Hz;
        ticks = 0;
        active = false;
        waitingForReset = false;
    }

    private void Refresh(bool establish)
    {
        for (int i = 0; i < cars.Length; i++)
        {
            var car = cars[i];
            var position = ToNumerics(car.Body.GlobalPosition);
            var projection = track.Project(position, establish ? -1 : field[i].Track.Segment);
            var contact = car.ReadContact();
            if (contact == SurfaceContact.Air && Math.Abs(projection.Lateral) > track.Width / 2 + 2)
                contact = SurfaceContact.Off;
            bool hitWall = car.TouchesWall();
            bool outside = contact is SurfaceContact.Pit or SurfaceContact.Off;
            if (i == 0) learnerOutside = outside;
            if (establish) rules.EstablishPosition(car.Id, position, projection);
            else rules.Observe(car.Id, position, projection, 1f / Observation.Hz, contact, hitWall,
                car.HalfSize.X * 2, car.Body.LinearVelocity.Length());
            var progress = rules.Get(car.Id);
            bool legal = !outside && !hitWall;
            if (establish) routes[i] = new RouteProgress(progress.Distance, car.Body.GlobalPosition, legal);
            else routes[i].Advance(progress.Distance, car.Body.GlobalPosition, legal, 1f / Observation.Hz);
            field[i] = TrafficCar.Observe(track, car, projection);
        }
    }

    private void Reply(bool reset)
    {
        var images = new Dictionary<int, byte[]>();
        var observations = new Dictionary<int, float[]>();
        for (int i = 0; i < cars.Length; i++)
        {
            if (controls[i] is "expert" or "residual")
            {
                var cmd = drivers[i].Drive(track, cars[i], field, i, (float)Observation.Repeat / Observation.Hz,
                    rules.Get(cars[i].Id).Finished).Clamped();
                bases[i] = ExpertInput(i, cmd);
            }
            if (i != 0 && controls[i] is "expert" or "parked") continue;
            if (vision)
            {
                var (view, chase) = cameras[i];
                float delta = (float)Observation.Repeat / Observation.Hz;
                chase.SampleMotion(cars[i].Body, delta);
                chase.Update(cars[i], DrivingView.Chase, delta);
                images[i] = view.Capture();
                continue;
            }
            bool skill = score.Skill;
            observations[i] = encoders[i].Encode(track, cars, field, i, skill && cars.Length > 1 ? (i == 0 ? 1 : 0) : -1,
                skill ? 0 : cars.Length == 1 ? -1 : 1, (float)score.TimeLeft(rules.Elapsed),
                Math.Clamp(1 - routes[i].Travel / goal, 0, 1),
                routes[i].Behind, actions[i], reset ? 0 : ticks,
                controls[i] == "residual" ? drivers[i] : null, bases[i]);
        }
        var p = rules.Get(cars[0].Id);
        if (!reset && !p.Finished)
            score.ScoreActionChange(new Vector2(commands[0].Steering, commands[0].Throttle - commands[0].Brake), previousCommand);
        Send(new { observations, images, reward = score.Parts.Sum(), terminated = score.End.Length > 0,
            info = new { physics_steps = reset ? 0 : ticks, end_reason = score.End, success = score.Success,
                lateral_metres = field[0].Track.Lateral, forward_speed = cars[0].ReadState().ForwardSpeed,
                track_metres = p.Distance, track_length = track.Length, lap_started = p.Started, lap_start = p.LapStart,
                elapsed = rules.Elapsed, rank = rules.PositionOf(cars[0].Id), laps = Math.Max(0, p.LapCount - 1), valid_laps = p.ValidLaps,
                penalty_seconds = p.PenaltyTime, result_seconds = p.Finished ? p.ResultTime : (double?)null,
                best_lap = double.IsFinite(p.BestLap) ? p.BestLap : (double?)null, contacts = score.Contacts,
                major_contacts = score.MajorContacts, legal_metres = score.Metres, offtrack_seconds = score.Offtrack,
                clean_pass = score.CleanPass, reward_parts = score.Parts,
                player_input = new[] { actions[0].X, actions[0].Y },
                drive_direction = (int)commands[0].Direction,
                executed_action = new[] { commands[0].Steering, commands[0].Throttle - commands[0].Brake } } });
    }

    private void Apply(JsonElement requested)
    {
        previousCommand = new Vector2(commands[0].Steering, commands[0].Throttle - commands[0].Brake);
        for (int i = 0; i < cars.Length; i++)
        {
            var action = bases[i];
            if (controls[i] == "parked") action = new Vector2(0, -1);
            if (controls[i] is "policy" or "residual")
            {
                var a = requested.GetProperty(i.ToString());
                var network = new Vector2(a[0].GetSingle(), a[1].GetSingle());
                if (!network.IsFinite() || Math.Abs(network.X) > 1 || Math.Abs(network.Y) > 1)
                    throw new InvalidDataException("Policy action out of range");
                if (keyboard && (network.X != MathF.Round(network.X) || network.Y != MathF.Round(network.Y)))
                    throw new InvalidDataException("Expected discrete keyboard input");
                var residualScale = keyboard ? Vector2.One : new Vector2(Observation.ResidualScale[0], Observation.ResidualScale[1]);
                action = controls[i] == "policy" ? network : (action + network * residualScale).Clamp(-Vector2.One, Vector2.One);
            }
            if (i == 0 && rules.Get(cars[i].Id).Finished) action = Vector2.Zero;
            actions[i] = action;
        }
        score.Begin();
        ApplyHeldInputs();
        ticks = 0;
        active = true;
    }

    // Convert the expert's desired wheel/pedal command into a device request before recording a demonstration.
    private Vector2 ExpertInput(int i, DriverCommand target)
    {
        float pedal = target.Throttle - target.Brake;
        if (cars[i].ReadState().Gear < 0)
            pedal = 1; // The player's accelerator requests a return to forward at a stop.
        else if (pedal > 0)
            pedal = MathF.Sqrt(pedal);
        if (!UsesKeyboard(i)) return new Vector2(target.Steering, pedal);

        // Release near straight ahead. Otherwise tap towards the target and use feedback from the last tick.
        float steer = Math.Abs(target.Steering) < 0.02f ? 0 : Math.Sign(target.Steering - commands[i].Steering);
        return new Vector2(steer, MathF.Round(pedal, MidpointRounding.AwayFromZero));
    }

    private bool UsesKeyboard(int index) => keyboard && (index == 0 || !fixedOpponents || controls[index] != "expert");

    private void ApplyHeldInputs()
    {
        for (int i = 0; i < cars.Length; i++)
        {
            var held = actions[i];
            bool keys = UsesKeyboard(i);
            // Obstacles are stationary fixtures. Hold the original service brake without a driver.
            commands[i] = controls[i] == "parked" ? new DriverCommand(0, 0, 1) :
                inputs[i].ReadControls(cars[i].ReadState(), true, 1f / Observation.Hz,
                    keys && held.X < 0, keys && held.X > 0, keys ? 0 : held.X,
                    Math.Max(0, held.Y), Math.Max(0, -held.Y));
            cars[i].ApplyInput(commands[i]);
        }
    }

    public override void _ExitTree() => socket?.Dispose();
}
