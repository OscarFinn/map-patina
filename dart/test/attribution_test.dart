// Widget-level tests for AttributionButton -- runs under flutter_tester with
// no engine/bindings involved (the button is pure Dart/Flutter, no ffi).
// WidgetsApp supplies a Navigator without pulling in Material, matching this
// package's material-free convention (see map_view.dart's imports). A fixed
// view size makes the panel's geometry assertions exact rather than relative.
library;

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:map_patina/map_patina.dart';

const _kScreenSize = Size(400, 800);

Future<void> _pumpButton(WidgetTester tester) async {
  tester.view.physicalSize = _kScreenSize;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);

  await tester.pumpWidget(
    WidgetsApp(
      color: const Color(0xFFFFFFFF),
      home: const Center(child: AttributionButton()),
      pageRouteBuilder: <T>(settings, builder) => PageRouteBuilder<T>(
        settings: settings,
        pageBuilder: (context, animation, secondaryAnimation) =>
            builder(context),
      ),
    ),
  );
}

void main() {
  testWidgets('renders a tappable button', (tester) async {
    await _pumpButton(tester);

    expect(find.byType(AttributionButton), findsOneWidget);
  });

  testWidgets(
    'tap opens a bottom panel, full width and half the screen tall, '
    'listing every credit string',
    (tester) async {
      await _pumpButton(tester);

      await tester.tap(find.byType(AttributionButton));
      await tester.pumpAndSettle();

      for (final credit in mapAttributionCredits) {
        expect(find.text(credit), findsOneWidget);
      }

      final panel = find.byWidgetPredicate(
        (w) =>
            w is DecoratedBox &&
            (w.decoration as BoxDecoration).color == kAttributionPanelColor,
      );
      expect(panel, findsOneWidget);
      final rect = tester.getRect(panel);
      expect(rect.left, 0);
      expect(rect.right, _kScreenSize.width, reason: 'full width');
      expect(rect.bottom, _kScreenSize.height, reason: 'anchored to bottom');
      expect(
        rect.height,
        _kScreenSize.height * kAttributionPanelHeightFraction,
        reason: 'covers kAttributionPanelHeightFraction of the screen',
      );
    },
  );

  testWidgets(
    "credit text sits under an explicit DefaultTextStyle, never the "
    "framework's unstyled fallback",
    (tester) async {
      await _pumpButton(tester);

      await tester.tap(find.byType(AttributionButton));
      await tester.pumpAndSettle();

      final style = DefaultTextStyle.of(
        tester.element(find.text(mapAttributionCredits.first)),
      ).style;

      expect(style.color, kAttributionTextColor);
      expect(style.fontSize, kAttributionTextSize);
    },
  );

  testWidgets('credits constant holds exactly the MapTiler/OSM lines', (
    tester,
  ) async {
    expect(mapAttributionCredits, [
      '© MapTiler',
      '© OpenStreetMap contributors',
    ]);
  });
}
