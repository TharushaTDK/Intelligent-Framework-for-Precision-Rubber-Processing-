import { useCallback, useEffect, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { FadeInView } from '../../components/FadeInView';
import { colors, radii, spacing } from '../../constants/theme';
import { getBatchAlertHistory } from '../../services/smokehouseApi';
import type { BatchAlertHistory, FireRiskAlert } from '../../types/smokehouse';
import { RiskPill } from '../smokehouse/DryingHighlight';
import { useFireRiskAlerts } from './useFireRiskAlerts';

const time = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—';

const levelColor = (level: string) => (level === 'Critical' ? colors.critical : level === 'Warning' ? colors.warning : colors.success);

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

  return (
    <View style={[styles.card, critical ? styles.cardCritical : alerts.length ? styles.cardWarning : null]}>
      <View style={styles.rowBetween}>
        <Text style={styles.panelHeading}>Fire-risk alerts</Text>
        {alerts.length > 0 ? (
          <View style={[styles.count, { backgroundColor: critical ? colors.critical : colors.warning }]}>
            <Text style={[styles.countText, !critical && { color: colors.textPrimary }]}>{alerts.length} active</Text>
          </View>
        ) : null}
      </View>
      <Text style={styles.disclaimer}>
        Experimental prediction, not a fire alarm.
      </Text>

      {!overview && !state.error ? <Text style={styles.muted}>Checking alerts…</Text> : null}
      {state.error ? <Text style={styles.error}>{state.error}</Text> : null}

      {overview && alerts.length === 0 ? (
        <Text style={styles.none}>No active fire-risk alerts{batchCode ? ' for this batch' : ''}</Text>
      ) : null}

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

      {health.length > 0 ? <Text style={styles.subheading}>Monitoring problems</Text> : null}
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
  cardWarning: { borderColor: colors.warning },
  cardCritical: { borderColor: colors.critical, borderWidth: 2 },
  heading: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  subheading: { fontSize: 13, fontWeight: '700', color: colors.textPrimary, marginTop: spacing.xs },
  disclaimer: { fontSize: 11, color: colors.textSecondary, lineHeight: 16, fontStyle: 'italic' },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600' },
  updated: { fontSize: 11, color: colors.textSecondary },
  alertRow: { borderLeftWidth: 4, paddingLeft: spacing.sm, gap: 2 },
  alertBox: { borderRadius: radii.md, borderWidth: 1.5, padding: spacing.sm + 4, gap: 2 },
  alertBoxCritical: { backgroundColor: '#FDECEA', borderColor: colors.critical },
  alertBoxWarning: { backgroundColor: '#FFF6E0', borderColor: colors.warning },
  alertLevel: { fontSize: 20, fontWeight: '800', color: colors.textPrimary },
  alertAction: { fontSize: 14, fontWeight: '700', color: colors.textPrimary },
  panelHeading: { fontSize: 18, fontWeight: '800', color: colors.textPrimary },
  none: { fontSize: 15, fontWeight: '700', color: colors.primary },
  count: { borderRadius: radii.pill, paddingHorizontal: spacing.sm, paddingVertical: 3 },
  countText: { fontSize: 12, fontWeight: '800', color: colors.textOnPrimary },
  alertMeta: { fontSize: 13, fontWeight: '600', color: colors.textPrimary },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm, marginTop: spacing.xs },
  status: { fontSize: 12, color: colors.textPrimary, flexShrink: 1 },
  ackButton: { borderWidth: 1.5, borderColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 6 },
  ackText: { fontSize: 12, fontWeight: '700', color: colors.primary },
  footnote: { fontSize: 11, color: colors.textSecondary },
  healthRow: { gap: 2 },
  healthTitle: { fontSize: 13, fontWeight: '600', color: colors.warning },
});
