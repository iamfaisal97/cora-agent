import { Button } from "@/components/ui/button";
import { useBaseConfig } from "@/lib/base/config-provider";
import {
  ThreadListItemMorePrimitive,
  ThreadListItemPrimitive,
  ThreadListPrimitive,
  useAuiState,
} from "@assistant-ui/react";
import {
  ArchiveIcon,
  MoreHorizontalIcon,
  PlusIcon,
  RotateCcwIcon,
  SearchIcon,
  TrashIcon,
} from "lucide-react";
import { Fragment, useMemo, useState, type FC } from "react";

export const ThreadList: FC = () => {
  const [query, setQuery] = useState("");

  return (
    <ThreadListPrimitive.Root className="aui-root aui-thread-list-root flex flex-col gap-2">
      <ThreadListNew />
      <label className="border-border/80 bg-background/60 focus-within:border-foreground/25 flex h-10 items-center gap-2 rounded-lg border px-3 transition-colors">
        <SearchIcon className="text-muted-foreground size-4" aria-hidden />
        <span className="sr-only">Search conversations</span>
        <input
          type="search"
          aria-label="Search conversations"
          autoComplete="off"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search threads"
          className="placeholder:text-muted-foreground min-w-0 flex-1 bg-transparent text-sm outline-none"
        />
      </label>
      <ThreadListItems query={query} />
      <ArchivedThreadListItems query={query} />
      <ThreadListEmptyState query={query} />
    </ThreadListPrimitive.Root>
  );
};

const DAY_IN_MS = 86_400_000;

const dateGroupLabel = (
  date: Date | undefined,
  startOfToday: number,
): string => {
  if (!date || date.getTime() >= startOfToday) return "Today";
  if (date.getTime() >= startOfToday - DAY_IN_MS) return "Yesterday";
  return "Earlier";
};

type ThreadListGroup = { label: string; indices: number[] };

const ThreadListItems: FC<{ query: string }> = ({ query }) => {
  const threadIds = useAuiState((s) => s.threads.threadIds);
  const threadItems = useAuiState((s) => s.threads.threadItems);

  const groups = useMemo<ThreadListGroup[]>(() => {
    const itemsById = new Map(threadItems.map((item) => [item.id, item]));
    const normalizedQuery = query.trim().toLocaleLowerCase();
    const indices = threadIds
      .map((id, index) => ({
        index,
        item: itemsById.get(id),
      }))
      .filter(({ item }) =>
        (item?.title ?? "New chat")
          .toLocaleLowerCase()
          .includes(normalizedQuery),
      )
      .map(({ index }) => index);
    const dates = threadIds.map((id) => itemsById.get(id)?.lastMessageAt);
    if (!dates.some(Boolean)) {
      return indices.length ? [{ label: "", indices }] : [];
    }

    const now = new Date();
    const startOfToday = new Date(
      now.getFullYear(),
      now.getMonth(),
      now.getDate(),
    ).getTime();
    const time = (index: number) =>
      dates[index]?.getTime() ?? Number.MAX_SAFE_INTEGER;
    indices.sort((a, b) => time(b) - time(a));

    const result: ThreadListGroup[] = [];
    for (const index of indices) {
      const label = dateGroupLabel(dates[index], startOfToday);
      const lastGroup = result[result.length - 1];
      if (lastGroup?.label === label) {
        lastGroup.indices.push(index);
      } else {
        result.push({ label, indices: [index] });
      }
    }
    return result;
  }, [query, threadIds, threadItems]);

  if (groups.length === 0) return null;

  return groups.map((group) => (
    <Fragment key={group.label}>
      {group.label && (
        <div className="aui-thread-list-group-label text-muted-foreground px-2.5 pt-4 pb-1 text-[11px] font-semibold tracking-[0.08em] uppercase">
          {group.label}
        </div>
      )}
      {group.indices.map((index) => (
        <ThreadListPrimitive.ItemByIndex
          key={threadIds[index]}
          index={index}
          components={{ ThreadListItem }}
        />
      ))}
    </Fragment>
  ));
};

const ArchivedThreadListItems: FC<{ query: string }> = ({ query }) => {
  const archivedThreadIds = useAuiState((s) => s.threads.archivedThreadIds);
  const threadItems = useAuiState((s) => s.threads.threadItems);
  const indices = useMemo(() => {
    const itemsById = new Map(threadItems.map((item) => [item.id, item]));
    const normalizedQuery = query.trim().toLocaleLowerCase();
    return archivedThreadIds
      .map((id, index) => ({ index, item: itemsById.get(id) }))
      .filter(({ item }) =>
        (item?.title ?? "New chat")
          .toLocaleLowerCase()
          .includes(normalizedQuery),
      )
      .map(({ index }) => index);
  }, [archivedThreadIds, query, threadItems]);

  if (indices.length === 0) return null;

  return (
    <>
      <div className="aui-thread-list-group-label text-muted-foreground px-2.5 pt-4 pb-1 text-[11px] font-semibold tracking-[0.08em] uppercase">
        Archived
      </div>
      {indices.map((index) => (
        <ThreadListPrimitive.ItemByIndex
          key={archivedThreadIds[index]}
          index={index}
          archived
          components={{ ThreadListItem: ArchivedThreadListItem }}
        />
      ))}
    </>
  );
};

const ThreadListEmptyState: FC<{ query: string }> = ({ query }) => {
  const threadIds = useAuiState((s) => s.threads.threadIds);
  const archivedThreadIds = useAuiState((s) => s.threads.archivedThreadIds);
  const threadItems = useAuiState((s) => s.threads.threadItems);
  const hasVisibleThread = useMemo(() => {
    const itemsById = new Map(threadItems.map((item) => [item.id, item]));
    const normalizedQuery = query.trim().toLocaleLowerCase();
    return [...threadIds, ...archivedThreadIds].some((id) =>
      (itemsById.get(id)?.title ?? "New chat")
        .toLocaleLowerCase()
        .includes(normalizedQuery),
    );
  }, [archivedThreadIds, query, threadIds, threadItems]);

  if (hasVisibleThread) return null;
  return (
    <p className="text-muted-foreground px-3 pt-5 text-xs">
      {query ? "No matching conversations" : "Your conversations will appear here."}
    </p>
  );
};

const ThreadListNew: FC = () => {
  const { assistant } = useBaseConfig();

  return (
    <ThreadListPrimitive.New asChild>
      <Button
        variant="ghost"
        className="aui-thread-list-new border-border/80 bg-background/80 hover:bg-accent data-active:bg-background h-10 justify-start gap-2 rounded-lg border px-3 text-sm font-medium"
      >
        <PlusIcon className="size-4" />
        {assistant.labels.newThread}
      </Button>
    </ThreadListPrimitive.New>
  );
};

const ThreadListItem: FC = () => {
  const { assistant } = useBaseConfig();

  return (
    <ThreadListItemPrimitive.Root className="aui-thread-list-item group hover:bg-accent focus-visible:bg-accent data-active:bg-accent flex h-9 items-center gap-1 rounded-lg transition-colors focus-visible:outline-none">
      <ThreadListItemPrimitive.Trigger className="aui-thread-list-item-trigger flex h-full min-w-0 flex-1 items-center px-2.5 text-start text-sm">
        <span className="aui-thread-list-item-title min-w-0 flex-1 truncate">
          <ThreadListItemPrimitive.Title fallback={assistant.labels.newChat} />
        </span>
      </ThreadListItemPrimitive.Trigger>
      <ThreadListItemMore archived={false} />
    </ThreadListItemPrimitive.Root>
  );
};

const ArchivedThreadListItem: FC = () => {
  const { assistant } = useBaseConfig();

  return (
    <ThreadListItemPrimitive.Root className="aui-thread-list-item group hover:bg-accent focus-visible:bg-accent flex h-9 items-center gap-1 rounded-lg transition-colors focus-visible:outline-none">
      <ThreadListItemPrimitive.Trigger className="aui-thread-list-item-trigger flex h-full min-w-0 flex-1 items-center px-2.5 text-start text-sm">
        <span className="aui-thread-list-item-title min-w-0 flex-1 truncate">
          <ThreadListItemPrimitive.Title fallback={assistant.labels.newChat} />
        </span>
      </ThreadListItemPrimitive.Trigger>
      <ThreadListItemMore archived />
    </ThreadListItemPrimitive.Root>
  );
};

const ThreadListItemMore: FC<{ archived: boolean }> = ({ archived }) => {
  return (
    <ThreadListItemMorePrimitive.Root sharedFocusGroup>
      <ThreadListItemMorePrimitive.Trigger asChild>
        <Button
          variant="ghost"
          size="icon"
          className="aui-thread-list-item-more data-[state=open]:bg-accent me-1.5 size-6 p-0 opacity-0 transition-opacity group-hover:opacity-100 group-data-active:opacity-100 data-[state=open]:opacity-100"
        >
          <MoreHorizontalIcon className="size-3.5" />
          <span className="sr-only">More options</span>
        </Button>
      </ThreadListItemMorePrimitive.Trigger>
      <ThreadListItemMorePrimitive.Content
        side="right"
        align="start"
        sideOffset={6}
        className="aui-thread-list-item-more-content bg-popover/95 text-popover-foreground data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95 data-[state=open]:animate-in data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[state=closed]:animate-out data-[side=bottom]:slide-in-from-top-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2 z-50 min-w-[8rem] overflow-hidden rounded-xl border p-1.5 shadow-lg backdrop-blur-sm"
      >
        {archived ? (
          <ThreadListItemPrimitive.Unarchive asChild>
            <ThreadListItemMorePrimitive.Item className="aui-thread-list-item-more-item hover:bg-accent hover:text-accent-foreground focus:bg-accent focus:text-accent-foreground flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none">
              <RotateCcwIcon className="size-4" />
              Restore
            </ThreadListItemMorePrimitive.Item>
          </ThreadListItemPrimitive.Unarchive>
        ) : (
          <ThreadListItemPrimitive.Archive asChild>
            <ThreadListItemMorePrimitive.Item className="aui-thread-list-item-more-item hover:bg-accent hover:text-accent-foreground focus:bg-accent focus:text-accent-foreground flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none">
              <ArchiveIcon className="size-4" />
              Archive
            </ThreadListItemMorePrimitive.Item>
          </ThreadListItemPrimitive.Archive>
        )}
        <ThreadListItemPrimitive.Delete asChild>
          <ThreadListItemMorePrimitive.Item className="aui-thread-list-item-more-item text-destructive hover:bg-destructive/10 hover:text-destructive focus:bg-destructive/10 focus:text-destructive flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none">
            <TrashIcon className="size-4" />
            Delete
          </ThreadListItemMorePrimitive.Item>
        </ThreadListItemPrimitive.Delete>
      </ThreadListItemMorePrimitive.Content>
    </ThreadListItemMorePrimitive.Root>
  );
};
