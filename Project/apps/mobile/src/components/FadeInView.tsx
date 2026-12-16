import { type ReactNode, useEffect } from 'react';
import { AccessibilityInfo, Animated, Easing, type StyleProp, useAnimatedValue, type ViewStyle } from 'react-native';

interface FadeInViewProps {
  children: ReactNode;
  /** Wait before starting, so cards can appear one after another. */
  delay?: number;
  /** Upward slide distance while fading in. */
  distance?: number;
  style?: StyleProp<ViewStyle>;
}

/**
 * Fades and slides its content in once, when it mounts. Give it a `key`
 * that changes with the content to replay the transition on new values.
 * Shown immediately when the device asks for reduced motion.
 */
export function FadeInView({ children, delay = 0, distance = 14, style }: FadeInViewProps) {
  const progress = useAnimatedValue(0);

  useEffect(() => {
    let cancelled = false;
    const animation = Animated.timing(progress, {
      toValue: 1,
      duration: 380,
      delay,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: true,
    });
    AccessibilityInfo.isReduceMotionEnabled()
      .catch(() => false)
      .then((reduced) => {
        if (cancelled) return;
        if (reduced) progress.setValue(1);
        else animation.start();
      });
    return () => {
      cancelled = true;
      animation.stop();
    };
  }, [progress, delay]);

  const translateY = progress.interpolate({ inputRange: [0, 1], outputRange: [distance, 0] });
  return <Animated.View style={[style, { opacity: progress, transform: [{ translateY }] }]}>{children}</Animated.View>;
}
