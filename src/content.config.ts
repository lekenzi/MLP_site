import { defineCollection } from 'astro:content';
import { z } from 'astro/zod';
import { glob } from 'astro/loaders';
export const collections = {
  chapters: defineCollection({ loader: glob({ pattern: '*.md', base: './src/content/chapters' }), schema: z.object({ n: z.number(), title: z.string(), blurb: z.string(), part: z.string(), source: z.string() }) }),
};
