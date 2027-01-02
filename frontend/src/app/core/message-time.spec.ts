import { dayLabel } from './message-time';

describe('dayLabel', () => {
  const now = new Date(2026, 0, 1, 0, 5).getTime(); // just after midnight, on New Year's Day

  it('goes by calendar day, not by 24 hours', () => {
    expect(dayLabel(new Date(2026, 0, 1, 0, 1).getTime(), now)).toBe('Today');
    expect(dayLabel(new Date(2025, 11, 31, 23, 59).getTime(), now)).toBe('Yesterday');
    expect(dayLabel(new Date(2025, 11, 30, 12).getTime(), now)).toBe('30 December 2025');
  });
});
