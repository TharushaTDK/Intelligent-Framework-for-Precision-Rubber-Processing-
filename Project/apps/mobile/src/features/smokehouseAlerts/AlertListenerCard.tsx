import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radii, spacing } from '../../constants/theme';
import { describeListener, isListenerRunning } from './alertListener';
import { useAlertListener } from './useAlertListener';

const toneColor = { ok: colors.success, pending: colors.warning, problem: colors.critical, idle: colors.textSecondary };

/**
 * Background fire-risk alert listener (native foreground service).
 * With smokehouseId, offers to start listening for that smokehouse;
 * without it, shows the status and a Stop button only.
 */
export function AlertListenerCard({ smokehouseId }: { smokehouseId?: string }) {
  const { available, snapshot, error, start, stop } = useAlertListener();
  const view = describeListener(snapshot, available);
  const running = isListenerRunning(snapshot?.status);
  const watching = !!smokehouseId && !!snapshot?.smokehouseIds.includes(smokehouseId);

  return (
    <View style={styles.card}>
      <View style={styles.rowBetween}>
        <Text style={styles.heading}>Background alert listener</Text>
        <Text style={[styles.status, { color: toneColor[view.tone] }]}>{view.label}</Text>
      </View>
      {/* Explained only when alerts may be missed. */}
      {view.tone === 'problem' || view.tone === 'pending' ? <Text style={styles.text}>{view.explanation}</Text> : null}
      {error ? <Text style={styles.error}>{error}</Text> : null}

      {available ? (
        <View style={styles.actions}>
          {smokehouseId && !(running && watching) ? (
            <Pressable accessibilityRole="button" style={styles.primary} onPress={() => void start(smokehouseId)}>
              <Text style={styles.primaryText}>{running ? `Also listen for ${smokehouseId}` : `Start listening for ${smokehouseId}`}</Text>
            </Pressable>
          ) : null}
          {running || snapshot?.status === 'stopped' || snapshot?.status === 'restricted' || snapshot?.status === 'unauthorized' ? (
            <Pressable accessibilityRole="button" style={styles.secondary} onPress={() => void stop()}>
              <Text style={styles.secondaryText}>{running ? 'Stop listening' : 'Dismiss'}</Text>
            </Pressable>
          ) : null}
        </View>
      ) : null}

      <Text style={styles.footnote}>
        Not a fire alarm. USB readings need this app open.
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.sm,
  },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm },
  heading: { fontSize: 15, fontWeight: '700', color: colors.textPrimary, flexShrink: 1 },
  status: { fontSize: 13, fontWeight: '800', textAlign: 'right' },
  text: { fontSize: 12, color: colors.textPrimary, lineHeight: 18 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600' },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  primary: { backgroundColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 8 },
  primaryText: { fontSize: 12, fontWeight: '700', color: colors.surface },
  secondary: { borderWidth: 1.5, borderColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 8 },
  secondaryText: { fontSize: 12, fontWeight: '700', color: colors.primary },
  footnote: { fontSize: 11, color: colors.textSecondary, lineHeight: 16 },
});
