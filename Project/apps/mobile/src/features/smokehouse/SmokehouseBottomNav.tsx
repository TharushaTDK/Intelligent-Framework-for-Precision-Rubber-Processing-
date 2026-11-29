import { router, usePathname } from 'expo-router';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors, spacing } from '../../constants/theme';

/** Main Component 3 screens of the bottom bar (shown on every Smokehouse page). */
export const SMOKEHOUSE_TABS = [
  { path: '/smokehouse', label: 'Home', icon: '⌂' },
  { path: '/smokehouse/batch', label: 'New Batch', icon: '+' },
  { path: '/smokehouse/running', label: 'Running', icon: '▶' },
  { path: '/smokehouse/devices', label: 'Devices', icon: '⚙︎' },
] as const;

/** Which tab a Smokehouse page belongs to; batch detail pages belong to Running. */
export function activeSmokehouseTab(pathname: string): string | null {
  if (pathname !== '/smokehouse' && !pathname.startsWith('/smokehouse/')) return null;
  const exact = SMOKEHOUSE_TABS.find((tab) => tab.path === pathname);
  return exact ? exact.path : '/smokehouse/running';
}

export function SmokehouseBottomNav() {
  const pathname = usePathname();
  const insets = useSafeAreaInsets();
  const current = activeSmokehouseTab(pathname);
  if (current === null) return null;

  return (
    <View style={[styles.bar, { paddingBottom: Math.max(insets.bottom, spacing.xs) }]} accessibilityRole="tablist">
      {/* Leaves Smokehouse: back to the main dashboard of the whole app. */}
      <Pressable
        accessibilityRole="button"
        accessibilityLabel="Back to main dashboard"
        onPress={() => router.dismissTo('/home')}
        style={styles.tab}
      >
        <Text style={styles.icon}>←</Text>
        <Text style={styles.label} numberOfLines={2}>
          {'Main\nDashboard'}
        </Text>
      </Pressable>
      {SMOKEHOUSE_TABS.map((tab) => {
        const active = tab.path === current;
        const here = tab.path === pathname;
        return (
          <Pressable
            key={tab.path}
            accessibilityRole="tab"
            accessibilityState={{ selected: active }}
            accessibilityLabel={tab.label}
            onPress={() => (here ? undefined : router.navigate(tab.path))}
            style={styles.tab}
          >
            <Text style={[styles.icon, active && styles.active]}>{tab.icon}</Text>
            <Text style={[styles.label, active && styles.active]} numberOfLines={2}>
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
  label: { fontSize: 11, lineHeight: 13, fontWeight: '600', color: colors.textSecondary, textAlign: 'center' },
  active: { color: colors.primary, fontWeight: '800' },
});
