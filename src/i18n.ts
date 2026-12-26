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

// Homepage sections, in order. Learning explains existing work; Research holds my own questions and experiments.
export type Section = 'learning' | 'research';
export const sections: { id: Section; title: string; description: string }[] = [
  { id: 'learning', title: 'Learning', description: 'Explanations of existing methods and systems.' },
  { id: 'research', title: 'Research', description: 'My own questions, answered with derivations and experiments.' },
];

// Order within a section. `file` is the markdown name in src/content/ (English) and src/content/zh/ (Chinese).
export const posts: { slug: string; file: string; section: Section }[] = [
  { slug: 'joint-vs-cascaded-generation', file: 'joint-vs-cascaded', section: 'learning' },
  { slug: 'distributed-dit-training', file: 'distributed-dit', section: 'learning' },
  { slug: 'judge-rl-data', file: 'judge-rl-data', section: 'learning' },
  { slug: 'understanding-optimizers-through-norms', file: 'norms', section: 'learning' },
  { slug: 'what-cfg-amplifies', file: 'cfg', section: 'learning' },
  { slug: 'when-the-reward-model-lies', file: 'reward-noise', section: 'research' },
  { slug: 'timestep-or-loss-weighting', file: 'timestep-weighting', section: 'research' },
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
