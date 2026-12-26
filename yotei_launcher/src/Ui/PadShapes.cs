using Avalonia;
using Avalonia.Media;

namespace Yotei;

/// The outlines of the controller. x = 0 is its middle, y = 0 the upper edge of the touchpad, and the body is 1194 wide, all measured on a photo of the real one.
static class PadShapes
{
    /// What the drawing covers, with the shoulder buttons.
    public static readonly Rect Area = new(-598, -74, 1196, 920);

    // The left half; the right one is its mirror picture.
    const string PlateD = "M-286 8C-262 8-249 18-243 38-234 76-219 124-208 164-202 186-203 204-213 223-227 248-262 282-284 316-322 374-358 446-384 514-414 596-436 676-458 742-467 770-479 795-497 802-508 806-520 804-532 799-556 788-572 773-580 747-592 708-598 650-597.500 596-596 480-574 356-540 240-522 178-500 124-474 78-456 47-432 27-400 17-364 8-322 8-286 8Z";
    // Sculpted contour planes on the white plate (clipped to Plate when drawn).
    const string PlateMidD = "M-420 12C-460 32-490 80-516 146-548 232-578 358-592 484-604 596-606 704-584 764-568 804-526 818-486 806-472 798-464 782-468 770-482 782-502 784-518 776-542 762-554 724-560 662-566 576-546 446-516 320-490 210-462 122-426 60-408 30-388 18-360 10L-420 12Z";
    const string PlateDeepD = "M-474 74C-504 128-532 204-556 296-582 400-598 512-598 606-598 688-588 756-560 788-536 812-502 814-480 802-498 800-518 796-532 784-556 764-568 720-574 654-580 572-568 456-544 344-526 262-506 160-474 78Z";
    const string PlateInnerD = "M-286 8C-262 8-249 18-243 38-234 76-219 124-208 164-202 186-203 204-213 223-227 248-262 282-284 316-322 374-358 446-384 514-414 596-436 676-458 742-467 770-479 795-497 802L-484 794C-470 778-458 750-448 718-424 646-398 564-370 494-342 426-308 360-272 304-250 270-216 236-202 212-192 194-192 178-198 156-209 116-223 70-232 34-238 14-254 4-286 8Z";
    const string PlateHiD = "M-442 46C-422 26-396 16-360 11-326 9-294 10-272 13";
    const string PlateSeamD = "M-286 8C-262 8-249 18-243 38-234 76-219 124-208 164-202 186-203 204-213 223-227 248-262 282-284 316-322 374-358 446-384 514-414 596-436 676-458 742-467 770-479 795-497 802";
    const string CoreD = "M4 36L-242 28-234 226-330 330-430 560-520 780-513 804-452 835C-442 840-434 839-427 830-416 814-408 794-400 772-374 700-346 622-318 548-304 516-282 504-242 504-198 505-166 510-118 511L4 511Z";
    // Subtle underside bevel along the core arch and inner grip edge.
    const string CoreArchD = "M-436 836C-428 832-418 814-404 780-378 708-350 626-322 550-308 516-286 504-242 504-198 505-166 510-118 511L0 511";
    // L1 bumper: slim bar hugging the upper shoulder curve above the white plate.
    const string BumperD = "M-454 48C-452 24-438 2-410-10-378-22-328-26-296-22-268-18-252-4-246 26L-296 48Z";
    const string BumperHiD = "M-438 14C-422-1-394-12-358-17-324-21-294-19-272-12";
    const string ShoulderSeamD = "M-454 50C-438 30-414 19-382 12-346 7-310 7-284 8";
    // L2 trigger: tucked slightly inward and rising cleanly behind L1.
    const string TriggerD = "M-426 6C-428-24-416-50-390-62-364-74-326-75-302-67-280-60-272-38-270-4L-348 12Z";
    const string TriggerHiD = "M-410-38C-398-54-376-65-346-68-318-70-296-64-284-52";
    // Touchpad recessed dark bezel and white touch surface.
    const string TouchWellD = "M-220 2C-146-5-72-7 0-7S146-5 220 2C236 4 242 14 239 28 233 70 219 130 208 172 198 208 178 228 142 230 60 232.500-60 232.500-142 230-178 228-198 208-208 172-219 130-233 70-239 28-242 14-236 4-220 2Z";
    const string TouchD = "M-212 9C-140 2-70 0 0 0S140 2 212 9C224 10 230 17 228 28 223 66 210 124 199 164 190 196 172 214 140 216 60 218.500-60 218.500-140 216-172 214-190 196-199 164-210 124-223 66-228 28-230 17-224 10-212 9Z";
    const string TouchHiD = "M-206 10C-138 3-68 1 0 1S138 3 206 10";
    const string StripD = "M-236 20C-229 64-215 124-204 166-195 198-180 218-158 223";
    const string KeyD = "M-16-89L16-89Q26.500-89 27.500-78L28-50Q28-43 23.500-38.500L5-21Q0-16.500-5-21L-23.500-38.500Q-28-43-28-50L-27.500-78Q-26.500-89-16-89Z";
    const string KeyWellD = "M-19-93L19-93Q31-93 32-80L32.500-48Q32.500-41 27.500-36L8-17Q0-10-8-17L-27.500-36Q-32.500-41-32.500-48L-32-80Q-31-93-19-93Z";
    /// The home button carries a ginkgo leaf instead of Sony's mark.
    const string LeafD = "M-2 14C-6 3-17-4-37-6-38-21-24-34-5-37L0-18 5-37C24-34 38-21 37-6 17-4 6 3 2 14 2 20 3 26 7 33L2 35C-1 28-2 21-2 14Z";

    public const double KeysX = 362, KeysY = 181, StickX = 162, StickY = 316;
    public static readonly string[] Turns = ["Up", "Right", "Down", "Left"];

    static readonly Matrix Mirror = Matrix.CreateScale(-1, 1);
    static Geometry Cut(string d, Matrix m) { var g = Geometry.Parse(d).Clone(); g.Transform = new MatrixTransform(m); return g; }
    static Geometry[] Pair(string d) => [Cut(d, Matrix.Identity), Cut(d, Mirror)];
    public static Matrix Turn(int quarter) => Matrix.CreateRotation(quarter * Math.PI / 2);

    // [0] left, [1] right
    public static readonly Geometry[] Plate = Pair(PlateD), PlateMid = Pair(PlateMidD), PlateDeep = Pair(PlateDeepD), PlateInner = Pair(PlateInnerD), PlateHi = Pair(PlateHiD), PlateSeam = Pair(PlateSeamD),
        Bumper = Pair(BumperD), BumperHi = Pair(BumperHiD), ShoulderSeam = Pair(ShoulderSeamD), Trigger = Pair(TriggerD), TriggerHi = Pair(TriggerHiD), Strip = Pair(StripD), CoreArch = Pair(CoreArchD);
    /// One piece, so that no seam shows in the middle.
    public static readonly Geometry Core = Whole(CoreD);
    static Geometry Whole(string d) => new CombinedGeometry(GeometryCombineMode.Union, Cut(d, Matrix.Identity), Cut(d, Mirror));
    public static readonly Geometry TouchWell = Geometry.Parse(TouchWellD), Touch = Geometry.Parse(TouchD), TouchHi = Geometry.Parse(TouchHiD), Leaf = Geometry.Parse(LeafD);
    /// Up, right, down, left.
    public static readonly Geometry[] Dpad = [.. Enumerable.Range(0, 4).Select(i => Cut(KeyD, Turn(i) * Matrix.CreateTranslation(-KeysX, KeysY)))];
    public static readonly Geometry[] DpadWell = [.. Enumerable.Range(0, 4).Select(i => Cut(KeyWellD, Turn(i) * Matrix.CreateTranslation(-KeysX, KeysY)))];
    public static readonly Matrix[] Slit = [Matrix.CreateRotation(-0.26) * Matrix.CreateTranslation(-269, 64), Matrix.CreateRotation(0.26) * Matrix.CreateTranslation(269, 64)];

    public static readonly Geometry Triangle = Geometry.Parse("M0-15.500L15 10.500H-15Z"), Cross = Geometry.Parse("M-12.500-12.500L12.500 12.500M12.500-12.500L-12.500 12.500"),
        Chevron = Geometry.Parse("M-8 4L0-4 8 4"), SwipeChevron = Geometry.Parse("M-7.500 3.750L0-3.750 7.500 3.750"), Tip = Geometry.Parse("M0-74L7.500-64.500H-7.500Z"),
        // three rays for Create, three bars for Options
        Icons = Geometry.Parse("M-292 33L-296.500 26.500M-282 29L-284 20.500M-272 29.500L-270.500 21M273 20.500H291M273 26H291M273 31.500H291");
    /// A quarter of a stick's ring, the upper one.
    public static readonly Geometry Arc = Geometry.Parse("M-37-39.500A54.500 54.500 0 0 1 37-39.500");
}
