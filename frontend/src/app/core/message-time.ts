const TIME = new Intl.DateTimeFormat('en-IN', { hour: 'numeric', minute: '2-digit' });
const DATE = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'long', year: 'numeric' });

export function timeLabel(at: number): string {
  return TIME.format(at);
}

/** "Today", "Yesterday" or the date. */
export function dayLabel(at: number, now = Date.now()): string {
  const yesterday = new Date(now);
  yesterday.setDate(yesterday.getDate() - 1);
  const day = new Date(at).toDateString();
  if (day === new Date(now).toDateString()) {
    return 'Today';
  }
  return day === yesterday.toDateString() ? 'Yesterday' : DATE.format(at);
}
