import { useCallback, useEffect, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { FadeInView } from '../../components/FadeInView';
import { colors, radii, shadows, spacing } from '../../constants/theme';
import { getBatchAlertHistory } from '../../services/smokehouseApi';
import type { BatchAlertHistory, FireRiskAlert } from '../../types/smokehouse';
import { RiskPill } from '../smokehouse/DryingHighlight';
import { useFireRiskAlerts } from './useFireRiskAlerts';

const time = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—';

const levelColor = (level: string) => (level === 'Critical' ? colors.critical : level === 'Warning' ? colors.warning : colors.success);

const HERO_ICON = { calm: '🛡️', warning: '⚠️', critical: '🔥', waiting: '⏳' } as const;

const heroTone = {
  calm: { backgroundColor: colors.primary },
  warning: { backgroundColor: '#F3C055' },
  critical: { backgroundColor: colors.critical },
  waiting: { backgroundColor: colors.textSecondary },
} as const;

/**
 * Active experimental fire-risk alerts and monitoring problems, refreshed
 * automatically. Pass batchCode to show only one batch.
 */
export function FireRiskAlertsPanel({ batchCode }: { batchCode?: string }) {
  const { state, monitor } = useFireRiskAlerts();
  const overview = state.overview;
  const alerts = (overview?.fire_risk ?? []).filter((alert) => !batchCode || alert.batch_code === batchCode);
  const health = (overview?.health ?? []).filter((alert) => !batchCode || alert.batch_code === batchCode);
  const critical = alerts.some((alert) => alert.level === 'Critical');

  const tone = !overview ? 'waiting' : critical ? 'critical' : alerts.length ? 'warning' : 'calm';
  const title = !overview
    ? state.error ? 'Alerts not available' : 'Checking alerts…'
    : alerts.length === 0
      ? 'No active alerts'
      : `${alerts.length} active ${alerts.length === 1 ? 'alert' : 'alerts'}`;

  return (
    <View style={styles.panel}>
      <FadeInView key={`${tone}-${alerts.length}`} distance={6} style={[styles.hero, heroTone[tone]]}>
        <View style={styles.heroHalo}>
          <View style={styles.heroIcon}>
            <Text style={styles.heroEmoji}>{HERO_ICON[tone]}</Text>
          </View>
        </View>
        <View style={styles.heroBody}>
          <Text style={[styles.heroLabel, tone === 'warning' && styles.heroDark]}>FIRE-RISK ALERTS</Text>
          <Text style={[styles.heroTitle, tone === 'warning' && styles.heroDark]}>{title}</Text>
          <Text style={[styles.heroNote, tone === 'warning' && styles.heroDark]}>Experimental prediction, not a fire alarm.</Text>
        </View>
      </FadeInView>

      {state.error ? <Text style={styles.error}>{state.error}</Text> : null}

      {alerts.map((alert) => (
        <FadeInView key={`${alert.alert_id}-${alert.level}`} distance={8}>
          <AlertRow
            alert={alert}
            acknowledged={state.acknowledged.includes(alert.alert_id)}
            onAcknowledge={() => void monitor.acknowledge(alert.alert_id)}
          />
        </FadeInView>
      ))}
      {alerts.length > 0 ? (
        <Text style={styles.footnote}>Alerts clear only when a newer prediction is Normal.</Text>
      ) : null}

      {health.length > 0 ? <Text style={styles.subheading}>Check your sensors</Text> : null}
      {health.map((item) => (
        <View key={item.alert_id} style={styles.healthRow}>
          <Text style={styles.healthTitle}>
            {item.batch_code}
            {item.layer_code ? ` · ${item.layer_code}` : ''} · {item.smokehouse_id}
          </Text>
          <Text style={styles.muted}>
            {item.detail} Since {time(item.since)}. Missing readings are never treated as Normal.
          </Text>
        </View>
      ))}

      {state.lastUpdatedAt ? <Text style={styles.updated}>Checked {time(state.lastUpdatedAt)} · updates automatically</Text> : null}
    </View>
  );
}

function AlertRow({ alert, acknowledged, onAcknowledge }: { alert: FireRiskAlert; acknowledged: boolean; onAcknowledge: () => void }) {
  return (
    <View style={[styles.alertBox, alert.level === 'Critical' ? styles.alertBoxCritical : styles.alertBoxWarning]}>
      <View style={styles.rowBetween}>
        <Text style={styles.alertLevel}>Layer {alert.layer_code}</Text>
        <RiskPill level={alert.level} />
      </View>
      <Text style={styles.alertAction}>
        {alert.level === 'Critical' ? 'Inspect the smokehouse in person now.' : 'Check the smokehouse in person soon.'}
      </Text>
      <Text style={styles.alertMeta}>
        Batch {alert.batch_code} · {alert.smokehouse_id}
      </Text>
      <Text style={styles.muted}>
        Since {time(alert.started_at)} · latest prediction {time(alert.last_prediction_at)}
        {alert.peak_level !== alert.level ? ` · peak ${alert.peak_level}` : ''}
      </Text>
      <View style={styles.rowBetween}>
        <Text style={styles.status}>{acknowledged ? 'Acknowledged' : 'Not acknowledged'}</Text>
        {!acknowledged ? (
          <Pressable accessibilityRole="button" onPress={onAcknowledge} style={styles.ackButton}>
            <Text style={styles.ackText}>Acknowledge</Text>
          </Pressable>
        ) : null}
      </View>
    </View>
  );
}

/** Full alert timeline for one batch (started, escalated, de-escalated, resolved). */
export function FireRiskAlertHistory({ batchCode, refreshKey }: { batchCode: string; refreshKey?: unknown }) {
  const [history, setHistory] = useState<BatchAlertHistory | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { state } = useFireRiskAlerts();

  const load = useCallback(() => {
    getBatchAlertHistory(batchCode)
      .then((data) => {
        setHistory(data);
        setError(null);
      })
      .catch(() => setError('Alert history could not be loaded.'));
  }, [batchCode]);

  // Reload whenever the monitor refreshes (new predictions) or on request.
  useEffect(load, [load, state.lastUpdatedAt, refreshKey]);

  const alerts = [...(history?.alerts ?? [])].reverse();
  return (
    <View style={styles.card}>
      <Text style={styles.heading}>Fire-risk alert history</Text>
      {error ? <Text style={styles.error}>{error}</Text> : null}
      {history && alerts.length === 0 ? <Text style={styles.muted}>No fire-risk alerts in this batch.</Text> : null}
      {alerts.map((alert) => (
        <View key={alert.alert_id} style={[styles.alertRow, { borderLeftColor: levelColor(alert.peak_level) }]}>
          <Text style={styles.alertMeta}>
            Layer {alert.layer_code} · peak {alert.peak_level} ·{' '}
            {alert.status === 'active' ? 'active' : alert.status === 'resolved' ? `resolved ${time(alert.resolved_at)}` : 'batch closed while unresolved'}
          </Text>
          {alert.events.map((event) => (
            <Text key={event.event_id} style={styles.muted}>
              {time(event.recorded_at)} — {event.kind} ({event.level})
            </Text>
          ))}
        </View>
      ))}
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
  panel: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    padding: spacing.sm + 4,
    gap: spacing.sm + 4,
    ...shadows.soft,
  },
  hero: { flexDirection: 'row', alignItems: 'center', gap: spacing.md, borderRadius: radii.md + 4, padding: spacing.md },
  heroHalo: { padding: 6, borderRadius: radii.pill, backgroundColor: 'rgba(255,255,255,0.25)' },
  heroIcon: { width: 48, height: 48, borderRadius: 24, backgroundColor: colors.surface, alignItems: 'center', justifyContent: 'center' },
  heroEmoji: { fontSize: 24 },
  heroBody: { flex: 1, gap: 2 },
  heroLabel: { fontSize: 11, fontWeight: '800', letterSpacing: 1.1, color: colors.textOnPrimary },
  heroTitle: { fontSize: 21, fontWeight: '800', color: colors.textOnPrimary },
  heroNote: { fontSize: 12, color: colors.textOnPrimary, lineHeight: 17 },
  heroDark: { color: colors.textPrimary },
  heading: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  subheading: { fontSize: 13, fontWeight: '700', color: colors.textPrimary, marginTop: spacing.xs },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600' },
  updated: { fontSize: 11, color: colors.textSecondary },
  alertRow: { borderLeftWidth: 4, paddingLeft: spacing.sm, gap: 2 },
  alertBox: { borderRadius: radii.md + 4, padding: spacing.md, gap: 4 },
  alertBoxCritical: { backgroundColor: '#FDECEA' },
  alertBoxWarning: { backgroundColor: '#FFF6E0' },
  alertLevel: { fontSize: 20, fontWeight: '800', color: colors.textPrimary },
  alertAction: { fontSize: 14, fontWeight: '700', color: colors.textPrimary },
  alertMeta: { fontSize: 13, fontWeight: '600', color: colors.textPrimary },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm, marginTop: spacing.xs },
  status: { fontSize: 12, color: colors.textPrimary, flexShrink: 1 },
  ackButton: { minHeight: 40, justifyContent: 'center', backgroundColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md },
  ackText: { fontSize: 13, fontWeight: '700', color: colors.textOnPrimary },
  footnote: { fontSize: 11, color: colors.textSecondary },
  healthRow: { gap: 2, backgroundColor: '#FFF9EB', borderRadius: radii.md, padding: spacing.sm + 4 },
  healthTitle: { fontSize: 13, fontWeight: '700', color: '#8A5A00' },
});
