import { Routes } from '@angular/router';

import { Chat } from './chat/chat';
import { Evaluation } from './evaluation/evaluation';

export const routes: Routes = [
  { path: '', component: Chat },
  { path: 'evaluation', component: Evaluation },
  { path: '**', redirectTo: '' },
];
