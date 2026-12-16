import { Stack } from 'expo-router';
import { View } from 'react-native';

import { SmokehouseBottomNav } from '../../features/smokehouse/SmokehouseBottomNav';
import { SmokehouseFlowProvider } from '../../features/smokehouse/SmokehouseFlowContext';

export default function SmokehouseLayout() {
  return (
    <SmokehouseFlowProvider>
      <View style={{ flex: 1 }}>
        <Stack screenOptions={{ headerShown: false, animation: 'fade_from_bottom' }} />
        {/* Home / New Batch / Running / Devices; hidden on detail screens. */}
        <SmokehouseBottomNav />
      </View>
    </SmokehouseFlowProvider>
  );
}
