# TACTA Scorer (Android)

Point the camera at a finished TACTA table, take a photo, and get the score: the number of
pure white dots showing, grouped by the colour around them. Colours are **not predefined**; the app
discovers them by grouping like colours together.

The app icon is a TACTA-style card: dark card, coloured edge shapes holding white dots, and a
numbered centre badge. It is drawn from a description of the cards, so if it doesn't match yours,
the colours and shapes are in the vector file `res/drawable/ic_launcher_foreground.xml` and are
easy to edit. (Android 7 and older use the PNGs in the `mipmap-*dpi` folders instead.)

## Build and run

1. Open the `TactaScorer` folder in **Android Studio** (Koala or newer). It downloads Gradle 8.9,
   the Android SDK 35 platform and the dependencies (CameraX, OpenCV 4.9.0 from Maven Central).
2. Plug in a phone (or start an emulator) and press **Run**.
3. Grant the camera permission. Use **Take photo**, or **Gallery** to score an existing photo.

Command line: run `gradle wrapper` once to create `gradlew`, then `./gradlew installDebug`.

## How the scoring works (`DotCounter.kt`)

1. Downscale to at most 2000 px, blur slightly, convert to HSV and CIELAB.
2. "White" = low saturation and high brightness. The brightness cut-off is the first slider.
3. Keep blobs that are round and **solid**. A white blob with a hole in it (anything inside the
   dot, such as the centre dot's mark) is not a pure white dot and is skipped. The inside of the
   dot must also be flat white: on a blurry or low-resolution photo the small holes in digits such
   as 4 and 8 (the number on a card's coloured indicator) blur into a pale tint, so the dot's
   interior saturation is checked against the photo's own white level.
4. Look at a ring of pixels around each dot, ignoring neighbouring white. If most of it is **black**,
   the dot is ignored. Otherwise the ring's median colour (in CIELAB) is recorded.
5. Cluster those colours: dots whose surrounding colours are close enough end up in one group.
   Each group is one score line, shown with a swatch of its average colour. The names ("Red",
   "Teal", "Blue 1", ...) are only readable labels; the grouping never uses them.

## The result screen

After a photo is taken, the screen shows just the photo with every counted dot ringed (black halo,
inner ring in its group's colour, so a ring that clashes with the card means the dot was grouped
wrongly). Ignored white dots get a thin grey ring. Pinch to zoom, drag to pan, double-tap to jump
in and out, so each dot can be inspected.

The scores and sliders are in a panel on the right edge. **Tap the grab handle** (the dotted tab on
the right edge) or **drag it left** to slide the panel out, and drag it right or tap it again to put
it away. Back closes the panel first, then returns to the camera. The panel opens by itself if no
dots are found. Moving a slider keeps your zoom and position, so you can tune while looking at the
dots you care about.

## The two sliders (re-analyse the same photo when released)

- **White-dot sensitivity**: slide right if real dots are missed (dim cards), left if glare or
  the table is being counted.
- **Colour grouping**: slide left if two different colours are merged into one group, right if one
  colour is split into several groups (uneven lighting does this). In testing, going too far right
  merged pink with purple.

## Tips for accurate scores

- Shoot straight down, with even light and no glare on the cards.
- Even lighting matters most: a card in shadow and the same colour in bright light can look like
  two colours. The grouping slider compensates a bit.
- Black here means very dark pixels (brightness under 70 of 255), or dark pixels with little
  colour (brightness under 130 and low colourfulness), because cameras often render black cards as
  grey-green or teal-tinted. A scorable colour has to be clearly vivid to survive this. Adjust
  `BLACK_MAX_V`, `BLACK_SOFT_MAX_V` and `BLACK_MAX_CHROMA` in `DotCounter.kt` if a dark card colour is
  being treated as black, or a tinted black is still being counted as a colour.
- Sharp photos help: most false positives come from the white number on a card's indicator turning
  into a round blob when the photo is blurry or taken from far away. Step closer or hold still.
- If stray dots still appear, tighten `MIN_CIRCULARITY` (0.75) or `MIN_CORE_SAT_LIMIT` (38) in
  `DotCounter.kt`. If real dots start disappearing, loosen them.
- A white dot on a plain table that isn't black is counted as its own group (the table colour),
  so use a table surface that stays out of the way, or ignore that group.

## Testing

The detector logic was checked with a Python/OpenCV port using the same thresholds on synthetic
decks: eight arbitrary colours (including teal and pink), black shapes holding dots, hollow centre
dots, a centre dot on a black disc, three card-face colours, varying lighting and noise. All
dots were found, every colour formed exactly one group, and no black-surrounded or hollow dot was
counted. A second set had a coloured badge with a white number (0-20, three fonts, two badge
shapes) in the middle of every card, rendered at several resolutions, blurs, noise levels and
lighting tints: no number was counted as a dot and no real dot was lost. It has not yet been run on photos of a real TACTA set, so expect to tune the thresholds
(constants at the bottom of `DotCounter.kt`) once.
