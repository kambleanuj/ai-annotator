"use client";

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import Alert from "@/components/Alert";
import Editor from "@/components/editor/Editor";
import { api } from "@/lib/api";
import { fromApi, type AnnotationSet } from "@/lib/annotations";
import type { ImageInfo, ImageNeighbors, Label, Project } from "@/lib/types";

export default function ImagePageWrapper() {
  return (
    <Suspense fallback={<p className="text-slate-500">Loading…</p>}>
      <ImagePage />
    </Suspense>
  );
}

type Loaded = { image: ImageInfo; project: Project; labels: Label[]; annotations: AnnotationSet; nav: ImageNeighbors };

/**
 * Loads everything the editor needs for one image, then renders <Editor>.
 * Navigation keeps the status filter the user came from (?status=...).
 */
function ImagePage() {
  const params = useParams<{ id: string; imageId: string }>();
  const projectId = Number(params.id);
  const imageId = Number(params.imageId);
  const searchParams = useSearchParams();
  const status = searchParams.get("status");
  const checkOnOpen = searchParams.get("check") === "1";
  const query = status ? `?status=${status}` : "";
  const router = useRouter();

  const [data, setData] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [image, project, labels, annotations, nav] = await Promise.all([
        api.get<ImageInfo>(`/api/images/${imageId}`),
        api.get<Project>(`/api/projects/${projectId}`),
        api.get<Label[]>(`/api/projects/${projectId}/labels`),
        api.get<AnnotationSet>(`/api/images/${imageId}/annotations`),
        api.get<ImageNeighbors>(`/api/images/${imageId}/neighbors${query}`),
      ]);
      setData({ image, project, labels, nav, annotations: { ...annotations, annotations: annotations.annotations.map(fromApi) as AnnotationSet["annotations"] } });
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, [imageId, projectId, query]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- load on navigation
    load();
  }, [load]);

  if (error)
    return (
      <Alert>
        {error} <Link href={`/projects/${projectId}${query}`} className="underline">Back to images</Link>
      </Alert>
    );
  if (!data || data.image.id !== imageId) return <p className="text-slate-500">Loading image…</p>;

  return (
    <Editor
      key={`${imageId}-${data.project.annotation_mode}`} // fresh editor state per image and per mode
      image={data.image}
      labels={data.labels}
      mode={data.project.annotation_mode}
      initial={data.annotations}
      nav={data.nav}
      backHref={`/projects/${projectId}${query}`}
      onNavigate={(id) => router.push(`/projects/${projectId}/images/${id}${query}`)}
      checkOnOpen={checkOnOpen}
      onModeChange={async (annotation_mode) => {
        try {
          await api.patch(`/api/projects/${projectId}`, { annotation_mode });
          await load(); // the editor reopens in the new mode with the saved annotations
        } catch (e) {
          setError((e as Error).message);
        }
      }}
      onLabelAdded={(l) => setData((d) => (d ? { ...d, labels: [...d.labels, l] } : d))}
    />
  );
}
