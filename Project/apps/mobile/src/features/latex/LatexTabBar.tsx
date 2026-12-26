import { router, usePathname } from 'expo-router';
import { useEffect, useState } from 'react';
import { Keyboard, Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors, spacing } from '../../constants/theme';

type TabRoute = '/latex' | '/latex/batch' | '/latex/whatif' | '/latex/stock' | '/latex/history';

type Tab = { route: TabRoute; label: string; icon: string; screens: string[] };

// each tab also lights up for the screens that belong to it
const TABS: Tab[] = [
  { route: '/latex', label: 'Home', icon: '🏠', screens: ['/latex'] },
  { route: '/latex/batch', label: 'New Batch', icon: '➕', screens: ['/latex/batch', '/latex/result', '/latex/guide'] },
  { route: '/latex/whatif', label: 'Plan', icon: '📊', screens: ['/latex/whatif'] },
  { route: '/latex/stock', label: 'Acid', icon: '🧪', screens: ['/latex/stock'] },
  { route: '/latex/history', label: 'History', icon: '📋', screens: ['/latex/history', '/latex/details', '/latex/timer'] },
];

function open(tab: Tab, pathname: string) {
  if (pathname === tab.route) return;
  // back to the latex home first so old screens do not pile up behind the tab
  router.dismissTo('/latex');
  if (tab.route !== '/latex') router.push(tab.route);
}

// bottom tabs shown only on the Component 2 screens
export function LatexTabBar() {
  const pathname = usePathname();
  const insets = useSafeAreaInsets();
  const [keyboardOpen, setKeyboardOpen] = useState(false);

  // hide while typing so the bar does not sit on top of the keyboard
  useEffect(() => {
    const show = Keyboard.addListener('keyboardDidShow', () => setKeyboardOpen(true));
    const hide = Keyboard.addListener('keyboardDidHide', () => setKeyboardOpen(false));
    return () => {
      show.remove();
      hide.remove();
    };
  }, []);

  if (keyboardOpen) return null;

  return (
    <View style={[styles.bar, { paddingBottom: Math.max(insets.bottom, spacing.sm) }]}>
      {TABS.map((tab) => {
        const active = tab.screens.includes(pathname);
        return (
          <Pressable
            key={tab.route}
            accessibilityRole="tab"
            accessibilityState={{ selected: active }}
            accessibilityLabel={tab.label}
            onPress={() => open(tab, pathname)}
            style={({ pressed }) => [styles.tab, pressed && styles.pressed]}
          >
            <View style={[styles.iconWrap, active && styles.iconWrapActive]}>
              <Text style={styles.icon}>{tab.icon}</Text>
            </View>
            <Text style={[styles.label, active && styles.labelActive]} numberOfLines={1}>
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
  tab: {
    flex: 1,
    alignItems: 'center',
    gap: 2,
    paddingVertical: 2,
  },
  pressed: {
    opacity: 0.6,
  },
  iconWrap: {
    paddingHorizontal: 14,
    paddingVertical: 3,
    borderRadius: 14,
  },
  iconWrapActive: {
    backgroundColor: '#E4F2E8',
  },
  icon: {
    fontSize: 18,
  },
  label: {
    fontSize: 11,
    fontWeight: '600',
    color: colors.textSecondary,
  },
  labelActive: {
    color: colors.primary,
    fontWeight: '800',
  },
});
