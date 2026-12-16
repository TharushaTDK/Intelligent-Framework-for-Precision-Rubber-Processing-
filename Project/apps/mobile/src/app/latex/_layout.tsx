import { Stack } from 'expo-router';

import { useBatchAlerts } from '../../features/latex/useBatchAlerts';

export default function LatexLayout() {
  // alerts for running batches show on every latex screen
  useBatchAlerts();
  return <Stack screenOptions={{ headerShown: false }} />;
}
