import { Stack } from 'expo-router';
import { View } from 'react-native';

import { LatexTabBar } from '../../features/latex/LatexTabBar';

import { useBatchAlerts } from '../../features/latex/useBatchAlerts';

export default function LatexLayout() {
  // alerts for running batches show on every latex screen
  useBatchAlerts();
  return (
    <View style={{ flex: 1 }}>
      <View style={{ flex: 1 }}>
        <Stack screenOptions={{ headerShown: false }} />
      </View>
      <LatexTabBar />
    </View>
  );
}
