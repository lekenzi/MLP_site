import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import { remarkPlugins, rehypePlugins } from './md-plugins.mjs';
const p = createMarkdownProcessor({ remarkPlugins, rehypePlugins, smartypants: false, shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' } } });
export const md = async (s: string) => (await (await p).render(s)).code;
