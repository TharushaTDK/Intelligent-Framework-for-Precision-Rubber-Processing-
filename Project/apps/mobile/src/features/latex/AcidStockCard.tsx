import { useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radii, spacing } from '../../constants/theme';
import type { AcidStockResponse, CoagulationRecommendationResponse } from '../../types/latex';
import { formatAcid } from './BatchSummaryCard';
import { Card, tints } from './ui';

const PANS = 5;
const DAYS = 7;
const CHART_HEIGHT = 110;
const DAY_NAMES = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

type Day = { key: string; label: string; acid: number; batches: number; today: boolean };

function dayKey(date: Date): string {
  return `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
}

// acid taken by started batches on each of the last 7 days, oldest first
export function acidByDay(batches: CoagulationRecommendationResponse[], now = new Date()): Day[] {
  const days: Day[] = [];
  for (let back = DAYS - 1; back >= 0; back -= 1) {
    const date = new Date(now.getFullYear(), now.getMonth(), now.getDate() - back);
    days.push({ key: dayKey(date), label: back === 0 ? 'Today' : DAY_NAMES[date.getDay()], acid: 0, batches: 0, today: back === 0 });
  }
  for (const batch of batches) {
    if (batch.acid_used_mL == null || !batch.started_at) continue;
    const day = days.find((d) => d.key === dayKey(new Date(batch.started_at as string)));
    if (!day) continue;
    day.acid += batch.acid_used_mL;
    day.batches += 1;
  }
  return days;
}

// rounds the top of the scale up to a tidy number
function niceMax(value: number): number {
  if (value <= 0) return 100;
  const step = value <= 500 ? 100 : value <= 2000 ? 250 : 1000;
  return Math.ceil(value / step) * step;
}

type Props = {
  stock: AcidStockResponse | null;
  batches: CoagulationRecommendationResponse[];
  onOpen: () => void;
};

export function AcidStockCard({ stock, batches, onOpen }: Props) {
  const days = acidByDay(batches);
  const [picked, setPicked] = useState(DAYS - 1);

  const low = Boolean(stock?.low_stock);
  const stockColor = low ? tints.danger.strong : tints.acid.strong;
  const amount = stock?.stock_mL ?? null;
  const average = stock?.average_batch_acid_mL ?? null;
  // the bar is full at five average batches, same as the acid screen jar
  const full = average ? average * PANS : 1000;
  const level = amount != null ? Math.min(amount / full, 1) : 0;
  const left = stock?.batches_left ?? null;
  const filledPans = left != null ? Math.min(left, PANS) : 0;

  const top = niceMax(Math.max(...days.map((d) => d.acid), average ?? 0));
  const weekTotal = days.reduce((sum, d) => sum + d.acid, 0);
  const shown = days[picked];

  return (
    <Card style={low ? styles.cardLow : undefined}>
      <Pressable accessibilityRole="button" accessibilityLabel="Open acid stock" onPress={onOpen}>
        <View style={styles.headRow}>
          <Text style={styles.title}>🧪 Acid Stock</Text>
          <Text style={styles.link}>Update ›</Text>
        </View>

        {amount == null ? (
          <Text style={styles.muted}>Not entered yet. Tap to add your 1% acid solution.</Text>
        ) : (
          <>
            <View style={styles.amountRow}>
              <Text style={styles.amount}>{formatAcid(amount)}</Text>
              <Text style={styles.amountUnit}>in stock</Text>
              {low ? <Text style={styles.lowTag}>⚠ Low stock</Text> : null}
            </View>

            <View
              style={styles.levelTrack}
              accessibilityLabel={`Stock level ${Math.round(level * 100)} percent of five batches`}
            >
              <View style={[styles.levelFill, { width: `${level * 100}%`, backgroundColor: stockColor }]} />
            </View>

            <View style={styles.pansRow}>
              <View style={styles.pans} accessibilityLabel={`${left ?? 0} batches left`}>
                {Array.from({ length: PANS }, (_, i) => (
                  <View
                    key={i}
                    style={[
                      styles.pan,
                      i < filledPans ? { backgroundColor: stockColor, borderColor: stockColor } : styles.panEmpty,
                    ]}
                  />
                ))}
              </View>
              <Text style={styles.pansText}>
                {left != null ? `${left} ${left === 1 ? 'batch' : 'batches'} left` : 'Batches left —'}
              </Text>
            </View>
          </>
        )}
      </Pressable>

      <View style={styles.divider} />

      <View style={styles.headRow}>
        <Text style={styles.chartTitle}>Acid used · last 7 days</Text>
        <Text style={styles.muted}>{formatAcid(weekTotal)} total</Text>
      </View>

      <Text style={styles.picked}>
        {shown.label === 'Today' ? 'Today' : shown.label}: {formatAcid(shown.acid)}
        {shown.batches ? ` · ${shown.batches} ${shown.batches === 1 ? 'batch' : 'batches'}` : ' · no batch'}
      </Text>

      <View style={styles.chart}>
        <Text style={styles.axisTop}>{formatAcid(top)}</Text>
        <View style={styles.plot}>
          {average ? (
            <View style={[styles.avgLine, { bottom: (average / top) * CHART_HEIGHT }]}>
              <Text style={styles.avgText}>avg batch</Text>
            </View>
          ) : null}
          {days.map((day, i) => {
            const height = day.acid > 0 ? Math.max((day.acid / top) * CHART_HEIGHT, 4) : 0;
            const active = i === picked;
            return (
              <Pressable
                key={day.key}
                accessibilityRole="button"
                accessibilityLabel={`${day.label}, ${formatAcid(day.acid)} acid, ${day.batches} batches`}
                onPress={() => setPicked(i)}
                style={styles.slot}
              >
                <View style={[styles.bar, { height, backgroundColor: tints.acid.strong }, active && styles.barOn]} />
              </Pressable>
            );
          })}
        </View>
        <View style={styles.labels}>
          {days.map((day, i) => (
            <Text key={day.key} style={[styles.dayLabel, i === picked && styles.dayLabelOn]}>
              {day.label}
            </Text>
          ))}
        </View>
      </View>
      <Text style={styles.hint}>Tap a bar to see that day.</Text>
    </Card>
  );
}

const styles = StyleSheet.create({
  cardLow: {
    borderColor: tints.danger.strong,
  },
  headRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: spacing.sm,
  },
  title: {
    fontSize: 16,
    fontWeight: '800',
    color: colors.textPrimary,
  },
  link: {
    fontSize: 13,
    fontWeight: '700',
    color: colors.primary,
  },
  muted: {
    fontSize: 12,
    color: colors.textSecondary,
    fontWeight: '600',
  },
  amountRow: {
    flexDirection: 'row',
    alignItems: 'baseline',
    gap: spacing.xs,
    marginTop: spacing.sm,
    flexWrap: 'wrap',
  },
  amount: {
    fontSize: 28,
    fontWeight: '800',
    color: colors.textPrimary,
  },
  amountUnit: {
    fontSize: 13,
    color: colors.textSecondary,
    fontWeight: '600',
  },
  lowTag: {
    marginLeft: 'auto',
    fontSize: 12,
    fontWeight: '800',
    color: tints.danger.strong,
    backgroundColor: tints.danger.soft,
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: radii.sm,
    overflow: 'hidden',
  },
  levelTrack: {
    height: 14,
    borderRadius: 7,
    backgroundColor: '#EFE7DC',
    overflow: 'hidden',
    marginTop: spacing.sm,
  },
  levelFill: {
    height: '100%',
    borderRadius: 7,
  },
  pansRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: spacing.sm,
  },
  pans: {
    flexDirection: 'row',
    gap: 6,
  },
  pan: {
    width: 26,
    height: 14,
    borderWidth: 2,
    borderBottomLeftRadius: 10,
    borderBottomRightRadius: 10,
    borderTopLeftRadius: 3,
    borderTopRightRadius: 3,
  },
  panEmpty: {
    backgroundColor: colors.surface,
    borderColor: '#CDBFAE',
  },
  pansText: {
    fontSize: 14,
    fontWeight: '800',
    color: colors.textPrimary,
  },
  divider: {
    height: 1,
    backgroundColor: colors.border,
    marginVertical: spacing.xs,
  },
  chartTitle: {
    fontSize: 14,
    fontWeight: '800',
    color: colors.textPrimary,
  },
  picked: {
    fontSize: 13,
    fontWeight: '700',
    color: colors.textPrimary,
  },
  chart: {
    marginTop: spacing.xs,
  },
  axisTop: {
    fontSize: 10,
    color: colors.textSecondary,
    marginBottom: 2,
  },
  plot: {
    height: CHART_HEIGHT,
    flexDirection: 'row',
    alignItems: 'flex-end',
    gap: 2,
    borderBottomWidth: 1,
    borderBottomColor: '#CDBFAE',
    borderTopWidth: 1,
    borderTopColor: colors.border,
  },
  avgLine: {
    position: 'absolute',
    left: 0,
    right: 0,
    borderTopWidth: 1,
    borderStyle: 'dashed',
    borderTopColor: colors.textSecondary,
  },
  avgText: {
    position: 'absolute',
    right: 0,
    bottom: 1,
    fontSize: 10,
    color: colors.textSecondary,
    backgroundColor: colors.surface,
    paddingHorizontal: 2,
  },
  slot: {
    flex: 1,
    height: '100%',
    justifyContent: 'flex-end',
    alignItems: 'center',
  },
  bar: {
    width: '62%',
    borderTopLeftRadius: 4,
    borderTopRightRadius: 4,
  },
  // the picked day gets a dark outline, the colour stays the same
  barOn: {
    borderWidth: 2,
    borderColor: colors.textPrimary,
  },
  labels: {
    flexDirection: 'row',
    gap: 2,
    marginTop: 4,
  },
  dayLabel: {
    flex: 1,
    textAlign: 'center',
    fontSize: 11,
    color: colors.textSecondary,
  },
  dayLabelOn: {
    color: colors.textPrimary,
    fontWeight: '800',
  },
  hint: {
    fontSize: 11,
    color: colors.textSecondary,
  },
});
