import { router, usePathname } from 'expo-router';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors, spacing } from '../../constants/theme';

/** Main Component 3 screens reachable from the bottom bar (detail screens keep Back). */
export const SMOKEHOUSE_TABS = [
  { path: '/smokehouse', label: 'Home', icon: '⌂' },
  { path: '/smokehouse/batch', label: 'New Batch', icon: '+' },
  { path: '/smokehouse/running', label: 'Running', icon: '▶' },
  { path: '/smokehouse/devices', label: 'Devices', icon: '⚙︎' },
] as const;

export function isSmokehouseTab(pathname: string): boolean {
  return SMOKEHOUSE_TABS.some((tab) => tab.path === pathname);
}

export function SmokehouseBottomNav() {
  const pathname = usePathname();
  const insets = useSafeAreaInsets();
  if (!isSmokehouseTab(pathname)) return null;

  return (
    <View style={[styles.bar, { paddingBottom: Math.max(insets.bottom, spacing.xs) }]} accessibilityRole="tablist">
      {SMOKEHOUSE_TABS.map((tab) => {
        const active = tab.path === pathname;
        return (
          <Pressable
            key={tab.path}
            accessibilityRole="tab"
            accessibilityState={{ selected: active }}
            accessibilityLabel={tab.label}
            onPress={() => (active ? undefined : router.navigate(tab.path))}
            style={styles.tab}
          >
            <Text style={[styles.icon, active && styles.active]}>{tab.icon}</Text>
            <Text style={[styles.label, active && styles.active]} numberOfLines={1}>
              {tab.label}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  bar: {
    flexDirection: 'row',
    backgroundColor: colors.surface,
    borderTopWidth: 1,
    borderTopColor: colors.border,
    paddingTop: spacing.xs,
  },
  tab: { flex: 1, alignItems: 'center', justifyContent: 'center', paddingVertical: 6, gap: 2 },
  icon: { fontSize: 20, lineHeight: 24, color: colors.textSecondary },
  label: { fontSize: 12, fontWeight: '600', color: colors.textSecondary },
  active: { color: colors.primary, fontWeight: '800' },
});
