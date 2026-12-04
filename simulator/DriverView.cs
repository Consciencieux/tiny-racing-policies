using Godot;

namespace Racing.Game.Racing;

internal sealed class DriverView
{
    public const int Width = 160, Height = 90, Frames = 4;
    private readonly SubViewport viewport;
    public Camera3D Camera { get; }

    public DriverView(Node parent)
    {
        viewport = new SubViewport { Size = new Vector2I(Width, Height), World3D = parent.GetViewport().World3D,
            RenderTargetUpdateMode = SubViewport.UpdateMode.Disabled, GuiDisableInput = true };
        parent.AddChild(viewport);
        Camera = new Camera3D { Current = true, Far = 4000, PhysicsInterpolationMode = Node.PhysicsInterpolationModeEnum.Off };
        viewport.AddChild(Camera);
    }

    public byte[] Capture()
    {
        viewport.RenderTargetUpdateMode = SubViewport.UpdateMode.Once;
        RenderingServer.ForceDraw(false);
        using var image = viewport.GetTexture().GetImage();
        if (image == null || image.GetWidth() != Width || image.GetHeight() != Height)
            throw new InvalidOperationException("The player camera did not render a frame");
        image.Convert(Image.Format.Rgb8);
        return image.GetData();
    }
}
