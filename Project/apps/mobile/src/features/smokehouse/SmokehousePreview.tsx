import { StyleSheet, Text, View } from 'react-native';

import { colors, radii, spacing } from '../../constants/theme';
import type { LayerCode } from '../../types/smokehouse';

const HOUSE_WIDTH = 236;
const EAVES = 14;
const MAX_HANGING = 12;
const WALL = '#2B6A49';
const SHEET = '#E3B06F';
// Top of the house first, as the farmer sees it.
const RACKS: LayerCode[] = ['L3', 'L2', 'L1'];

interface SmokehousePreviewProps {
  roofShape: 'flat' | 'gable';
  /** Sheets per layer; null until a valid number is typed. */
  sheets: Record<LayerCode, number | null>;
  totalSheets: number | null;
  area: number | null;
  /** Layers whose sensor answers now; null when readings are typed by hand. */
  workingSensors: LayerCode[] | null;
}

/** The farmer's own smokehouse, drawn from what is typed in the form. */
export function SmokehousePreview({ roofShape, sheets, totalSheets, area, workingSensors }: SmokehousePreviewProps) {
  const most = Math.max(1, ...RACKS.map((code) => sheets[code] ?? 0));
  const facts = [totalSheets !== null ? `${totalSheets} sheets` : null, area !== null ? `${area.toFixed(1)} m² floor` : null].filter(Boolean);
  return (
    <View style={styles.scene} accessible accessibilityLabel={`Your smokehouse with three layers. ${facts.join(', ') || 'Nothing entered yet'}.`}>
      <View style={styles.smoke}>
        <View style={[styles.puff, styles.puffSmall]} />
        <View style={styles.puff} />
        <View style={[styles.puff, styles.puffLarge]} />
      </View>
      {roofShape === 'gable' ? <View style={styles.gable} /> : <View style={styles.flat} />}
      <View style={styles.house}>
        {RACKS.map((code) => {
          const count = sheets[code];
          const hanging = count ? Math.max(1, Math.round((count / most) * MAX_HANGING)) : 0;
          const sensorOn = workingSensors?.includes(code) ?? false;
          return (
            <View key={code} style={styles.rack}>
              <Text style={styles.rackLabel}>{code}</Text>
              <View style={styles.flex}>
                <View style={styles.pole} />
                <View style={styles.sheets}>
                  {Array.from({ length: MAX_HANGING }, (_, index) => (
                    <View key={index} style={[styles.sheet, index >= hanging && styles.sheetEmpty]} />
                  ))}
                </View>
              </View>
              <Text style={styles.count}>{count ?? '–'}</Text>
              {workingSensors ? <View style={[styles.sensor, sensorOn && styles.sensorOn]} /> : null}
            </View>
          );
        })}
        <View style={styles.embers}>
          {[10, 18, 26, 18, 10].map((width, index) => (
            <View key={index} style={[styles.ember, { width }]} />
          ))}
        </View>
      </View>
      <Text style={styles.caption}>{facts.length ? facts.join('  ·  ') : 'Your smokehouse fills up as you type'}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  scene: { backgroundColor: colors.primaryDark, borderRadius: radii.lg, alignItems: 'center', paddingTop: spacing.md, paddingBottom: spacing.md },
  smoke: { flexDirection: 'row', alignItems: 'flex-end', gap: 6, height: 26, marginLeft: 70, marginBottom: 4 },
  puff: { width: 14, height: 14, borderRadius: 7, marginBottom: 6, backgroundColor: 'rgba(255,255,255,0.2)' },
  puffSmall: { width: 9, height: 9, borderRadius: 5, marginBottom: 0, backgroundColor: 'rgba(255,255,255,0.28)' },
  puffLarge: { width: 20, height: 20, borderRadius: 10, marginBottom: 6, backgroundColor: 'rgba(255,255,255,0.12)' },
  gable: {
    width: 0,
    height: 0,
    borderLeftWidth: HOUSE_WIDTH / 2 + EAVES,
    borderRightWidth: HOUSE_WIDTH / 2 + EAVES,
    borderBottomWidth: 46,
    borderLeftColor: 'transparent',
    borderRightColor: 'transparent',
    borderBottomColor: colors.accent,
  },
  flat: { width: HOUSE_WIDTH + EAVES * 2, height: 12, borderRadius: 3, backgroundColor: colors.accent, marginTop: 34 },
  house: { width: HOUSE_WIDTH, backgroundColor: WALL, borderBottomLeftRadius: 6, borderBottomRightRadius: 6, paddingHorizontal: 12, paddingTop: 12, gap: 10 },
  rack: { flexDirection: 'row', alignItems: 'center', gap: 8, height: 32 },
  rackLabel: { width: 20, fontSize: 12, fontWeight: '700', color: colors.textOnPrimary },
  pole: { height: 3, borderRadius: 2, backgroundColor: colors.primaryLight },
  sheets: { flexDirection: 'row', justifyContent: 'space-between', paddingHorizontal: 3 },
  sheet: { width: 7, height: 22, borderBottomLeftRadius: 2, borderBottomRightRadius: 2, backgroundColor: SHEET },
  sheetEmpty: { backgroundColor: 'rgba(255,255,255,0.1)' },
  count: { width: 32, fontSize: 13, fontWeight: '700', color: colors.textOnPrimary, textAlign: 'right' },
  sensor: { width: 10, height: 10, borderRadius: 5, borderWidth: 1.5, borderColor: colors.primaryLight },
  sensorOn: { backgroundColor: '#7CE3A4', borderColor: '#7CE3A4' },
  embers: { flexDirection: 'row', justifyContent: 'center', gap: 4, paddingBottom: 8 },
  ember: { height: 5, borderRadius: 3, backgroundColor: '#F08A3C' },
  caption: { marginTop: spacing.sm + 4, fontSize: 14, fontWeight: '600', color: colors.textOnPrimary },
});
