import { useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';

import { FormField } from '../../components/FormField';
import { PrimaryButton } from '../../components/PrimaryButton';
import { colors, spacing } from '../../constants/theme';
import { addCoagulationTime, toReadableMessage } from '../../services/latexApi';
import type { CoagulationRecommendationResponse } from '../../types/latex';
import { formatWater } from './BatchSummaryCard';
import { Card } from './ui';

// same limits as the backend, anything outside is a wrong entry
const DENSITY_MIN = 0.9;
const DENSITY_MAX = 1.1;

type Props = {
  batch: CoagulationRecommendationResponse;
  onSaved: (batch: CoagulationRecommendationResponse) => void;
  onError: (message: string | null) => void;
};

// density meter entry for a batch that has no coagulation time yet
export function DensityCard({ batch, onSaved, onError }: Props) {
  const [density, setDensity] = useState('');
  const [densityError, setDensityError] = useState<string | undefined>();
  const [saving, setSaving] = useState(false);

  async function save() {
    const value = Number(density);
    if (!density.trim() || !Number.isFinite(value) || value < DENSITY_MIN || value > DENSITY_MAX) {
      setDensityError('Enter the density meter reading in g/cm³, for example 0.9871.');
      return;
    }
    setDensityError(undefined);
    setSaving(true);
    onError(null);
    try {
      onSaved(await addCoagulationTime(batch.id, { diluted_latex_density_g_cm3: value }));
    } catch (err) {
      onError(toReadableMessage(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <Card>
      <Text style={styles.cardTitle}>Want to see the coagulation time?</Text>
      <Text style={styles.cardText}>
        Prepare the latex and water mixture: add{' '}
        {batch.water_acid ? formatWater(batch.water_acid.water_amount_L) : 'the'} of water to the latex and mix well.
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
      {saving ? (
        <View style={styles.loadingRow}>
          <ActivityIndicator color={colors.primary} />
          <Text style={styles.loadingText}>Predicting the coagulation time...</Text>
        </View>
      ) : (
        <PrimaryButton label="Get Coagulation Time" onPress={save} />
      )}
    </Card>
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
