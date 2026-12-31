import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import site from './src/site.mjs';
import { remarkPlugins, rehypePlugins } from './src/lib/md-plugins.mjs';
export default defineConfig({
  site: 'https://lekenzi.github.io',
  base: site.base,
  trailingSlash: 'always',
  markdown: { processor: unified({ remarkPlugins, rehypePlugins, smartypants: false }), syntaxHighlight: 'shiki', shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' } } },
});
