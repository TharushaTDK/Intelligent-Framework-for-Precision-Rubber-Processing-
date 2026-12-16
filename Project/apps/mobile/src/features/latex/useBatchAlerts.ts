import { router } from 'expo-router';
import { useEffect, useRef } from 'react';
import { Alert, AppState, Vibration } from 'react-native';

import { listRecommendations } from '../../services/latexApi';
import type { CoagulationAlert, CoagulationRecommendationResponse } from '../../types/latex';

// alert lists come from the server, the clock check runs on the phone
const REFRESH_MS = 60000;
const CHECK_MS = 5000;
// alerts older than this were missed while the app was closed, so they stay quiet
const FRESH_MS = 2 * 60000;

function alertTitle(alert: CoagulationAlert): string {
  if (alert.type === 'due') return 'Time reached';
  if (alert.type === 'overdue') return 'Overdue';
  return 'Progress';
}

// watches every running batch and pops up its alerts on whichever latex screen is open
export function useBatchAlerts() {
  const running = useRef<CoagulationRecommendationResponse[]>([]);
  const shown = useRef<Set<string>>(new Set());

  useEffect(() => {
    let active = true;

    async function refresh() {
      try {
        const response = await listRecommendations(50, 'in_progress');
        if (active) running.current = response.items;
      } catch {
        // keep the last list if the backend is briefly unreachable
      }
    }

    function check() {
      const now = Date.now();
      for (const batch of running.current) {
        for (const alert of batch.alerts) {
          const at = new Date(alert.alert_at).getTime();
          const key = `${batch.id}|${alert.alert_at}|${alert.type}`;
          if (at > now || shown.current.has(key)) continue;
          shown.current.add(key);
          if (now - at > FRESH_MS) continue;
          Vibration.vibrate(800);
          Alert.alert(alertTitle(alert), alert.message, [
            { text: 'OK', style: 'cancel' },
            {
              text: 'Open timer',
              onPress: () => router.push({ pathname: '/latex/timer', params: { id: String(batch.id) } }),
            },
          ]);
        }
      }
    }

    refresh();
    const refreshTimer = setInterval(refresh, REFRESH_MS);
    const checkTimer = setInterval(check, CHECK_MS);
    // a batch started or finished on another screen shows up straight away
    const appState = AppState.addEventListener('change', (state) => {
      if (state === 'active') refresh();
    });

    return () => {
      active = false;
      clearInterval(refreshTimer);
      clearInterval(checkTimer);
      appState.remove();
    };
  }, []);
}
