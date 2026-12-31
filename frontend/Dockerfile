# Build the Angular UI, then serve it with nginx, which also proxies /api to the backend.
FROM node:24-slim AS build
WORKDIR /ui
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM nginx:1.28-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /ui/dist/mother-ai-ui/browser /usr/share/nginx/html
EXPOSE 80
