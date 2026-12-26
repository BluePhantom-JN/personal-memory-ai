import { routes } from './app.routes';
import { Chat } from './chat/chat';

describe('routes', () => {
  it('opens the chat screen first', () => {
    expect(routes[0]).toEqual({ path: '', component: Chat });
  });
});
