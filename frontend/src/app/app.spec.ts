import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { App } from './app';
import { routes } from './app.routes';
import { Chat } from './chat/chat';
import { Evaluation } from './evaluation/evaluation';

describe('App', () => {
  it('opens the chat screen first and has an evaluation screen', () => {
    expect(routes[0]).toEqual({ path: '', component: Chat });
    expect(routes[1]).toEqual({ path: 'evaluation', component: Evaluation });
  });

  it('shows the project name and links to both screens', async () => {
    TestBed.configureTestingModule({ imports: [App], providers: [provideRouter([])] });
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const page: HTMLElement = fixture.nativeElement;
    expect(page.querySelector('h1')!.textContent).toBe('project-tree');
    expect([...page.querySelectorAll('nav a')].map((a) => a.getAttribute('href'))).toEqual([
      '/',
      '/evaluation',
    ]);
  });
});
