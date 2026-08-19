/// Tile credit disclosure: a small circled-"i" button and the plain panel
/// it opens. Deliberately outside `map_view.dart` -- no ffi, no engine
/// state, just static text over whatever host layout mounts it.
library;

import 'package:flutter/widgets.dart';

/// Credit lines [AttributionButton]'s panel lists, in display order. Static
/// -- deriving these from the tile source's own TileJSON is a separate
/// concern from this button.
const List<String> mapAttributionCredits = [
  '© MapTiler',
  '© OpenStreetMap contributors',
];

/// Circle diameter, logical px. Tune on device.
const double kAttributionButtonSize = 22.0;

/// Circle fill opacity -- low so the mark reads as a quiet corner label, not
/// a piece of UI chrome. Tune on device.
const double kAttributionButtonOpacity = 0.55;

/// Circle fill colour, before [kAttributionButtonOpacity]. Tune on device.
const Color kAttributionButtonColor = Color(0xFFFFFFFF);

/// "i" glyph colour, opaque. Tune on device.
const Color kAttributionGlyphColor = Color(0xFF3A3A3A);

/// "i" glyph size, logical px. Tune on device.
const double kAttributionGlyphSize = 14.0;

/// Backdrop colour behind the credit panel.
const Color kAttributionBarrierColor = Color(0x66000000);

/// Credit panel's background colour.
const Color kAttributionPanelColor = Color(0xFFFFFFFF);

/// Fraction of the screen height the credit panel covers, anchored to the
/// bottom edge.
const double kAttributionPanelHeightFraction = 0.5;

/// Credit text colour, against [kAttributionPanelColor].
const Color kAttributionTextColor = Color(0xFF1A1A1A);

/// Credit text size, logical px -- ordinary reading size. Set explicitly via
/// [DefaultTextStyle] on the panel so its [Text] children never fall back to
/// the framework's unstyled placeholder, which this package's bare
/// [Navigator] ancestor (no Material/Cupertino) would otherwise leave them at.
const double kAttributionTextSize = 14.0;

/// Small white circled-"i" button that opens a plain panel listing
/// [mapAttributionCredits]. Deliberately unassuming: legible over arbitrary
/// map content, never meant to draw the eye. Uses `showGeneralDialog` rather
/// than Material's `showDialog` so this package never needs a Material
/// ancestor -- only a [Navigator], which any host app supplies.
class AttributionButton extends StatelessWidget {
  const AttributionButton({super.key});

  void _showCredits(BuildContext context) {
    showGeneralDialog<void>(
      context: context,
      barrierLabel: 'Map credits',
      barrierDismissible: true,
      barrierColor: kAttributionBarrierColor,
      pageBuilder: (context, animation, secondaryAnimation) => const Align(
        alignment: Alignment.bottomCenter,
        child: _CreditsPanel(),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: () => _showCredits(context),
      child: Container(
        width: kAttributionButtonSize,
        height: kAttributionButtonSize,
        alignment: Alignment.center,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          color: kAttributionButtonColor.withValues(
            alpha: kAttributionButtonOpacity,
          ),
        ),
        child: Text(
          'i',
          style: TextStyle(
            color: kAttributionGlyphColor,
            fontSize: kAttributionGlyphSize,
            fontWeight: FontWeight.bold,
            fontStyle: FontStyle.italic,
            height: 1.0,
          ),
        ),
      ),
    );
  }
}

/// The plain credit panel [AttributionButton] opens -- text only, no links.
/// Full width, anchored to the bottom edge, covering
/// [kAttributionPanelHeightFraction] of the screen. Every [Text] child sits
/// under an explicit [DefaultTextStyle] -- see [kAttributionTextSize]'s doc
/// for why that's load-bearing here, not cosmetic.
class _CreditsPanel extends StatelessWidget {
  const _CreditsPanel();

  @override
  Widget build(BuildContext context) {
    final panelHeight =
        MediaQuery.sizeOf(context).height * kAttributionPanelHeightFraction;
    return SizedBox(
      width: double.infinity,
      height: panelHeight,
      child: DecoratedBox(
        decoration: const BoxDecoration(color: kAttributionPanelColor),
        child: DefaultTextStyle(
          style: const TextStyle(
            color: kAttributionTextColor,
            fontSize: kAttributionTextSize,
          ),
          child: Padding(
            padding: const EdgeInsets.all(20),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              spacing: 4,
              children: [
                for (final credit in mapAttributionCredits) Text(credit),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
