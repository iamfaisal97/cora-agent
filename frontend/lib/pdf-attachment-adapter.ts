import {
  generateId,
  type Attachment,
  type AttachmentAdapter,
  type CompleteAttachment,
  type PendingAttachment,
} from "@assistant-ui/core";

// Matches the backend's APP_UPLOAD_MAX_BYTES and stays under the ~4.5 MB
// request-body limit of Vercel functions, which proxy uploads to the backend.
const MAX_PDF_BYTES = 4 * 1024 * 1024;

export class PdfAttachmentAdapter implements AttachmentAdapter {
  readonly accept = "application/pdf,.pdf";

  private readonly files = new Map<string, File>();

  async add({ file }: { file: File }): Promise<PendingAttachment> {
    const isPdf =
      file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
    if (!isPdf) throw new Error("Only PDF documents can be attached.");
    if (file.size === 0) throw new Error("The selected PDF is empty.");
    if (file.size > MAX_PDF_BYTES) {
      throw new Error("The selected PDF exceeds the 4 MB upload limit.");
    }
    if (this.files.size > 0) {
      throw new Error("Only one PDF can be attached to each message.");
    }

    const id = generateId();
    this.files.set(id, file);
    return {
      id,
      type: "document",
      name: file.name,
      contentType: "application/pdf",
      file,
      status: { type: "requires-action", reason: "composer-send" },
    };
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    if (!this.files.has(attachment.id)) {
      throw new Error("The attached PDF is no longer available.");
    }
    return {
      ...attachment,
      status: { type: "complete" },
      content: [
        {
          type: "file",
          filename: attachment.name,
          data: attachment.id,
          mimeType: "application/pdf",
          sourceType: "id",
        },
      ],
    };
  }

  async remove(attachment: Attachment): Promise<void> {
    this.files.delete(attachment.id);
  }

  getFile(attachmentId: string): File | undefined {
    return this.files.get(attachmentId);
  }

  release(attachmentId: string): void {
    this.files.delete(attachmentId);
  }
}
