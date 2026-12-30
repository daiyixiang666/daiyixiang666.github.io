export type Lang = 'en' | 'zh';
export const langs: Lang[] = ['en', 'zh'];

// Site copy. The homepage is English only; Chinese exists per article (src/content/zh/).
export const ui = {
  en: {
    htmlLang: 'en',
    site: 'Yixiang Dai',
    intro: 'Independent researcher working on reinforcement learning for generative models, especially diffusion and flow models.',
    homeDescription: 'Notes on reinforcement learning for generative models, diffusion models, and optimization.',
    toc: 'ON THIS PAGE',
    skip: 'Skip to article',
  },
  zh: {
    htmlLang: 'zh-CN',
    site: 'Yixiang Dai',
    toc: '本页目录',
    skip: '跳到正文',
  },
} as const;

export const langLabel: Record<Lang, string> = { en: 'EN', zh: '中文' };

// Homepage sections, in order, by topic.
export type Section = 'rl' | 'deep-learning';
export const sections: { id: Section; title: string; description: string }[] = [
  { id: 'rl', title: 'RL Series', description: 'Rewards, judges, and reinforcement learning for generative models.' },
  { id: 'deep-learning', title: 'Deep Learning Series', description: 'Diffusion models, training systems, and optimization.' },
];

// Order within a section. `file` is the markdown name in src/content/ (English) and src/content/zh/ (Chinese).
export const posts: { slug: string; file: string; section: Section }[] = [
  { slug: 'judge-rl-data', file: 'judge-rl-data', section: 'rl' },
  { slug: 'when-the-reward-model-lies', file: 'reward-noise', section: 'rl' },
  { slug: 'joint-vs-cascaded-generation', file: 'joint-vs-cascaded', section: 'deep-learning' },
  { slug: 'distributed-dit-training', file: 'distributed-dit', section: 'deep-learning' },
  { slug: 'understanding-optimizers-through-norms', file: 'norms', section: 'deep-learning' },
  { slug: 'what-cfg-amplifies', file: 'cfg', section: 'deep-learning' },
  { slug: 'timestep-or-loss-weighting', file: 'timestep-weighting', section: 'deep-learning' },
];

export const homeHref = '/';
export const postHref = (lang: Lang, slug: string) => `${lang === 'zh' ? '/zh' : ''}/posts/${slug}/`;

type MdModule = {
  Content: any;
  frontmatter: { title: string; description: string; tocDepth?: number; widgets?: string };
  getHeadings: () => { depth: number; slug: string; text: string }[];
};

const enFiles = import.meta.glob<MdModule>('./content/*.md', { eager: true });
const zhFiles = import.meta.glob<MdModule>('./content/zh/*.md', { eager: true });

export function postModule(lang: Lang, file: string): MdModule | undefined {
  return lang === 'zh' ? zhFiles[`./content/zh/${file}.md`] : enFiles[`./content/${file}.md`];
}

export function postsIn(lang: Lang) {
  return posts.flatMap((p) => {
    const mod = postModule(lang, p.file);
    return mod ? [{ ...p, mod }] : [];
  });
}
