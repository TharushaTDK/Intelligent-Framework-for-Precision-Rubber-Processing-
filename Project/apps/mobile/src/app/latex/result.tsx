import { router, useLocalSearchParams } from 'expo-router';
import { useEffect, useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';

import { FormField } from '../../components/FormField';
import { PrimaryButton } from '../../components/PrimaryButton';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, spacing } from '../../constants/theme';
import { BatchSummaryCard, formatAcid, formatWater } from '../../features/latex/BatchSummaryCard';
import { Banner, Card, LatexScreen } from '../../features/latex/ui';
import { addCoagulationTime, getAcidStock, getRecommendation, toReadableMessage } from '../../services/latexApi';
import type { AcidStockResponse, CoagulationRecommendationResponse } from '../../types/latex';

// same limits as the backend, anything outside is a wrong entry
const DENSITY_MIN = 0.9;
const DENSITY_MAX = 1.1;

export default function BatchResult() {
  const { id } = useLocalSearchParams<{ id: string }>();

  const [batch, setBatch] = useState<CoagulationRecommendationResponse | null>(null);
  const [stock, setStock] = useState<AcidStockResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [addingTime, setAddingTime] = useState(false);
  const [density, setDensity] = useState('');
  const [densityError, setDensityError] = useState<string | undefined>();

  useEffect(() => {
    getRecommendation(Number(id))
      .then(setBatch)
      .catch((err) => setError(toReadableMessage(err)))
      .finally(() => setLoading(false));
    getAcidStock()
      .then(setStock)
      .catch(() => setStock(null));
  }, [id]);

  async function handleAddTime() {
    if (!batch) return;
    const value = Number(density);
    if (!density.trim() || !Number.isFinite(value) || value < DENSITY_MIN || value > DENSITY_MAX) {
      setDensityError('Enter the density meter reading in g/cm³, for example 0.9871.');
      return;
    }
    setDensityError(undefined);
    setAddingTime(true);
    setError(null);
    try {
      setBatch(await addCoagulationTime(batch.id, { diluted_latex_density_g_cm3: value }));
    } catch (err) {
      setError(toReadableMessage(err));
    } finally {
      setAddingTime(false);
    }
  }

  const needed = batch ? Math.round(batch.water_acid?.prepared_1pct_formic_acid_solution_mL ?? 0) : 0;
  const shortOfAcid = stock?.stock_mL != null && needed > 0 && stock.stock_mL < needed;

  return (
    <LatexScreen
      eyebrow="Step 2 of 3"
      title="Recommendation"
      subtitle="Saved as a batch. Follow the guide to prepare it and start the timer."
      footer={
        batch && batch.status === 'recommended' && batch.coagulation_time_hours !== null ? (
          <PrimaryButton
            label="Start Step-by-Step Guide  ›"
            onPress={() => router.push({ pathname: '/latex/guide', params: { id: String(batch.id) } })}
          />
        ) : null
      }
    >
      {loading ? (
        <View style={styles.loadingRow}>
          <ActivityIndicator color={colors.primary} />
          <Text style={styles.loadingText}>Loading the batch...</Text>
        </View>
      ) : null}

      {batch ? <BatchSummaryCard batch={batch} /> : null}

      {shortOfAcid ? (
        <Banner
          tone="danger"
          title="Not enough acid solution"
          text={`This batch needs ${formatAcid(needed)} but the stock has ${formatAcid(stock.stock_mL ?? 0)}. Prepare more and update the stock.`}
        />
      ) : stock?.stock_mL != null && needed > 0 ? (
        <Banner
          tone="info"
          title="Acid stock is enough"
          text={`${formatAcid(stock.stock_mL)} in stock, ${formatAcid(stock.stock_mL - needed)} left after this batch.`}
        />
      ) : null}

      {error ? <Banner tone="danger" text={error} /> : null}

      {batch && batch.coagulation_time_hours === null && batch.status === 'recommended' ? (
        <Card>
          <Text style={styles.cardTitle}>Want to see the coagulation time?</Text>
          <Text style={styles.cardText}>
            Prepare the latex and water mixture: add{' '}
            {batch.water_acid ? formatWater(batch.water_acid.water_amount_L) : 'the'} of water to the latex and
            mix well.
          </Text>
          <Text style={styles.cardText}>
            Measure the density of this mixture with the density meter and enter it below to get the time.
          </Text>
          <Text style={styles.cardText}>Add the acid only after entering the density.</Text>
          <FormField
            label="Density meter reading (g/cm³)"
            value={density}
            onChangeText={setDensity}
            placeholder="e.g. 0.9871"
            keyboardType="decimal-pad"
            error={densityError}
          />
          {addingTime ? (
            <View style={styles.loadingRow}>
              <ActivityIndicator color={colors.primary} />
              <Text style={styles.loadingText}>Predicting the coagulation time...</Text>
            </View>
          ) : (
            <PrimaryButton label="Get Coagulation Time" onPress={handleAddTime} />
          )}
        </Card>
      ) : null}

      {batch ? (
        <>
          {shortOfAcid ? <SecondaryButton label="Update Acid Stock" onPress={() => router.push('/latex/stock')} /> : null}
          <SecondaryButton
            label="Plan Your Batch"
            onPress={() =>
              router.push({
                pathname: '/latex/whatif',
                params: {
                  drc: String(batch.drc),
                  volume: String(batch.latex_volume_L),
                  ...(batch.latex_temperature_C !== null ? { temp: String(batch.latex_temperature_C) } : {}),
                  ...(batch.diluted_latex_density_g_cm3 !== null
                    ? { density: String(batch.diluted_latex_density_g_cm3) }
                    : {}),
                },
              })
            }
          />
          <SecondaryButton label="Done" onPress={() => router.dismissTo('/latex')} />
        </>
      ) : null}
    </LatexScreen>
  );
}

const styles = StyleSheet.create({
  cardTitle: {
    fontSize: 16,
    fontWeight: '800',
    color: colors.textPrimary,
  },
  cardText: {
    fontSize: 13,
    color: colors.textSecondary,
  },
  loadingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
    paddingVertical: spacing.md,
  },
  loadingText: {
    color: colors.textSecondary,
    fontSize: 13,
  },
});
