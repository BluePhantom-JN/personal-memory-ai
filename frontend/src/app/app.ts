import { Component } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';

@Component({
  selector: 'app-root',
  imports: [RouterLink, RouterLinkActive, RouterOutlet],
  template: `
    <header>
      <h1>project-tree</h1>
      <nav aria-label="Screens">
        <a
          routerLink="/"
          routerLinkActive="active"
          [routerLinkActiveOptions]="{ exact: true }"
          ariaCurrentWhenActive="page"
          >Conversation</a
        >
        <a routerLink="/evaluation" routerLinkActive="active" ariaCurrentWhenActive="page"
          >Evaluation</a
        >
      </nav>
    </header>
    <router-outlet />
  `,
  styleUrl: './app.scss',
})
export class App {}
