/**
 * 파일시스템 미들웨어 - 가상 파일시스템 도구 제공
 *
 * Deep Agent의 핵심 컴포넌트로, 6개의 파일 조작 도구를 제공합니다.
 * 이를 통해 에이전트는 대량의 컨텍스트를 파일로 관리하여 컨텍스트 윈도우를 절약할 수 있습니다.
 *
 * ## 제공 도구:
 * 1. **ls**: 디렉토리 내 파일 목록 조회
 * 2. **read_file**: 파일 내용 읽기 (라인 오프셋/제한 지원)
 * 3. **write_file**: 새 파일 작성 (중복 체크 포함)
 * 4. **edit_file**: 기존 파일 편집 (문자열 치환)
 * 5. **glob**: 패턴 매칭으로 파일 검색 (예: "**\/*.ts")
 * 6. **grep**: 파일 내용에서 정규식 검색
 *
 * ## 핵심 기능:
 *
 * ### 1. 플러그형 Backend 시스템
 * 파일 저장 위치를 선택할 수 있습니다:
 * - **StateBackend** (기본값): LangGraph 상태에 저장 (세션 내 임시)
 * - **StoreBackend**: LangGraph Store에 저장 (대화 간 영구)
 * - **FilesystemBackend**: 실제 파일시스템에 저장
 * - **CompositeBackend**: 여러 백엔드 결합 사용
 *
 * ### 2. 대용량 결과 자동 Eviction
 * - 도구 결과가 20,000 토큰(~80KB)을 초과하면 자동으로 파일로 저장
 * - 컨텍스트에는 "파일 경로 참조"만 남겨 토큰 절약
 * - 예: 웹 검색 결과 → /large_tool_results/tool_call_123 파일로 저장
 *
 * ### 3. LangGraph Command 기반 상태 업데이트
 * - LangGraph는 상태를 직접 변경하지 않고 Command 객체를 통해 업데이트
 * - write_file, edit_file은 Command를 반환하여 상태 업데이트
 * - 이를 통해 immutable한 상태 관리 보장
 *
 * ## 사용 예시:
 * ```typescript
 * // 웹 검색 결과를 파일에 저장
 * await agent.invoke({
 *   messages: [{ role: "user", content: "AI 뉴스를 검색하고 /research/ai_news.txt에 저장해줘" }]
 * });
 *
 * // 나중에 필요할 때 읽기
 * await agent.invoke({
 *   messages: [{ role: "user", content: "/research/ai_news.txt 파일에서 주요 내용 요약해줘" }]
 * });
 * ```
 */

import { createMiddleware, tool, ToolMessage } from "langchain";
import { Command, isCommand, getCurrentTaskInput } from "@langchain/langgraph";
import { z as z3 } from "zod/v3";
import { withLangGraph } from "@langchain/langgraph/zod";
import type {
  BackendProtocol,
  BackendFactory,
  FileData,
  StateAndStore,
} from "../backends/protocol.js";
import { StateBackend } from "../backends/state.js";
import { sanitizeToolCallId } from "../backends/utils.js";

/**
 * Zod v3 schema for FileData (re-export from backends)
 */
const FileDataSchema = z3.object({
  content: z3.array(z3.string()),
  created_at: z3.string(),
  modified_at: z3.string(),
});

export type { FileData };

/**
 * Merge file updates with support for deletions.
 */
function fileDataReducer(
  left: Record<string, FileData> | undefined,
  right: Record<string, FileData | null>,
): Record<string, FileData> {
  if (left === undefined) {
    const result: Record<string, FileData> = {};
    for (const [key, value] of Object.entries(right)) {
      if (value !== null) {
        result[key] = value;
      }
    }
    return result;
  }

  const result = { ...left };
  for (const [key, value] of Object.entries(right)) {
    if (value === null) {
      delete result[key];
    } else {
      result[key] = value;
    }
  }
  return result;
}

/**
 * Shared filesystem state schema.
 * Defined at module level to ensure the same object identity is used across all agents,
 * preventing "Channel already exists with different type" errors when multiple agents
 * use createFilesystemMiddleware.
 */
const FilesystemStateSchema = z3.object({
  files: withLangGraph(z3.record(z3.string(), FileDataSchema).default({}), {
    reducer: {
      fn: fileDataReducer,
      schema: z3.record(z3.string(), FileDataSchema.nullable()),
    },
  }),
});

/**
 * Resolve backend from factory or instance.
 *
 * @param backend - Backend instance or factory function
 * @param stateAndStore - State and store container for backend initialization
 */
function getBackend(
  backend: BackendProtocol | BackendFactory,
  stateAndStore: StateAndStore,
): BackendProtocol {
  if (typeof backend === "function") {
    return backend(stateAndStore);
  }
  return backend;
}

// System prompts
const FILESYSTEM_SYSTEM_PROMPT = `You have access to a virtual filesystem. All file paths must start with a /.

- ls: list files in a directory (requires absolute path)
- read_file: read a file from the filesystem
- write_file: write to a file in the filesystem
- edit_file: edit a file in the filesystem
- glob: find files matching a pattern (e.g., "**/*.py")
- grep: search for text within files`;

// Tool descriptions
export const LS_TOOL_DESCRIPTION = "List files and directories in a directory";
export const READ_FILE_TOOL_DESCRIPTION = "Read the contents of a file";
export const WRITE_FILE_TOOL_DESCRIPTION =
  "Write content to a new file. Returns an error if the file already exists";
export const EDIT_FILE_TOOL_DESCRIPTION =
  "Edit a file by replacing a specific string with a new string";
export const GLOB_TOOL_DESCRIPTION =
  "Find files matching a glob pattern (e.g., '**/*.py' for all Python files)";
export const GREP_TOOL_DESCRIPTION =
  "Search for a regex pattern in files. Returns matching files and line numbers";

/**
 * Create ls tool using backend.
 */
function createLsTool(
  backend: BackendProtocol | BackendFactory,
  options: { customDescription: string | undefined },
) {
  const { customDescription } = options;
  return tool(
    async (input, config) => {
      const stateAndStore: StateAndStore = {
        state: getCurrentTaskInput(config),
        store: (config as any).store,
      };
      const resolvedBackend = getBackend(backend, stateAndStore);
      const path = input.path || "/";
      const infos = await resolvedBackend.lsInfo(path);

      if (infos.length === 0) {
        return `No files found in ${path}`;
      }

      // Format output
      const lines: string[] = [];
      for (const info of infos) {
        if (info.is_dir) {
          lines.push(`${info.path} (directory)`);
        } else {
          const size = info.size ? ` (${info.size} bytes)` : "";
          lines.push(`${info.path}${size}`);
        }
      }
      return lines.join("\n");
    },
    {
      name: "ls",
      description: customDescription || LS_TOOL_DESCRIPTION,
      schema: z3.object({
        path: z3
          .string()
          .optional()
          .default("/")
          .describe("Directory path to list (default: /)"),
      }),
    },
  );
}

/**
 * Create read_file tool using backend.
 */
function createReadFileTool(
  backend: BackendProtocol | BackendFactory,
  options: { customDescription: string | undefined },
) {
  const { customDescription } = options;
  return tool(
    async (input, config) => {
      const stateAndStore: StateAndStore = {
        state: getCurrentTaskInput(config),
        store: (config as any).store,
      };
      const resolvedBackend = getBackend(backend, stateAndStore);
      const { file_path, offset = 0, limit = 2000 } = input;
      return await resolvedBackend.read(file_path, offset, limit);
    },
    {
      name: "read_file",
      description: customDescription || READ_FILE_TOOL_DESCRIPTION,
      schema: z3.object({
        file_path: z3.string().describe("Absolute path to the file to read"),
        offset: z3
          .number({ coerce: true })
          .optional()
          .default(0)
          .describe("Line offset to start reading from (0-indexed)"),
        limit: z3
          .number({ coerce: true })
          .optional()
          .default(2000)
          .describe("Maximum number of lines to read"),
      }),
    },
  );
}

/**
 * Create write_file tool using backend.
 */
function createWriteFileTool(
  backend: BackendProtocol | BackendFactory,
  options: { customDescription: string | undefined },
) {
  const { customDescription } = options;
  return tool(
    async (input, config) => {
      const stateAndStore: StateAndStore = {
        state: getCurrentTaskInput(config),
        store: (config as any).store,
      };
      const resolvedBackend = getBackend(backend, stateAndStore);
      const { file_path, content } = input;
      const result = await resolvedBackend.write(file_path, content);

      if (result.error) {
        return result.error;
      }

      // If filesUpdate is present, return Command to update state
      const message = new ToolMessage({
        content: `Successfully wrote to '${file_path}'`,
        tool_call_id: config.toolCall?.id as string,
        name: "write_file",
        metadata: result.metadata,
      });

      if (result.filesUpdate) {
        return new Command({
          update: { files: result.filesUpdate, messages: [message] },
        });
      }

      return message;
    },
    {
      name: "write_file",
      description: customDescription || WRITE_FILE_TOOL_DESCRIPTION,
      schema: z3.object({
        file_path: z3.string().describe("Absolute path to the file to write"),
        content: z3.string().describe("Content to write to the file"),
      }),
    },
  );
}

/**
 * Create edit_file tool using backend.
 */
function createEditFileTool(
  backend: BackendProtocol | BackendFactory,
  options: { customDescription: string | undefined },
) {
  const { customDescription } = options;
  return tool(
    async (input, config) => {
      const stateAndStore: StateAndStore = {
        state: getCurrentTaskInput(config),
        store: (config as any).store,
      };
      const resolvedBackend = getBackend(backend, stateAndStore);
      const { file_path, old_string, new_string, replace_all = false } = input;
      const result = await resolvedBackend.edit(
        file_path,
        old_string,
        new_string,
        replace_all,
      );

      if (result.error) {
        return result.error;
      }

      const message = new ToolMessage({
        content: `Successfully replaced ${result.occurrences} occurrence(s) in '${file_path}'`,
        tool_call_id: config.toolCall?.id as string,
        name: "edit_file",
        metadata: result.metadata,
      });

      // If filesUpdate is present, return Command to update state
      if (result.filesUpdate) {
        return new Command({
          update: { files: result.filesUpdate, messages: [message] },
        });
      }

      // External storage (filesUpdate is null)
      return message;
    },
    {
      name: "edit_file",
      description: customDescription || EDIT_FILE_TOOL_DESCRIPTION,
      schema: z3.object({
        file_path: z3.string().describe("Absolute path to the file to edit"),
        old_string: z3
          .string()
          .describe("String to be replaced (must match exactly)"),
        new_string: z3.string().describe("String to replace with"),
        replace_all: z3
          .boolean()
          .optional()
          .default(false)
          .describe("Whether to replace all occurrences"),
      }),
    },
  );
}

/**
 * Create glob tool using backend.
 */
function createGlobTool(
  backend: BackendProtocol | BackendFactory,
  options: { customDescription: string | undefined },
) {
  const { customDescription } = options;
  return tool(
    async (input, config) => {
      const stateAndStore: StateAndStore = {
        state: getCurrentTaskInput(config),
        store: (config as any).store,
      };
      const resolvedBackend = getBackend(backend, stateAndStore);
      const { pattern, path = "/" } = input;
      const infos = await resolvedBackend.globInfo(pattern, path);

      if (infos.length === 0) {
        return `No files found matching pattern '${pattern}'`;
      }

      return infos.map((info) => info.path).join("\n");
    },
    {
      name: "glob",
      description: customDescription || GLOB_TOOL_DESCRIPTION,
      schema: z3.object({
        pattern: z3.string().describe("Glob pattern (e.g., '*.py', '**/*.ts')"),
        path: z3
          .string()
          .optional()
          .default("/")
          .describe("Base path to search from (default: /)"),
      }),
    },
  );
}

/**
 * Create grep tool using backend.
 */
function createGrepTool(
  backend: BackendProtocol | BackendFactory,
  options: { customDescription: string | undefined },
) {
  const { customDescription } = options;
  return tool(
    async (input, config) => {
      const stateAndStore: StateAndStore = {
        state: getCurrentTaskInput(config),
        store: (config as any).store,
      };
      const resolvedBackend = getBackend(backend, stateAndStore);
      const { pattern, path = "/", glob = null } = input;
      const result = await resolvedBackend.grepRaw(pattern, path, glob);

      // If string, it's an error
      if (typeof result === "string") {
        return result;
      }

      if (result.length === 0) {
        return `No matches found for pattern '${pattern}'`;
      }

      // Format output: group by file
      const lines: string[] = [];
      let currentFile: string | null = null;
      for (const match of result) {
        if (match.path !== currentFile) {
          currentFile = match.path;
          lines.push(`\n${currentFile}:`);
        }
        lines.push(`  ${match.line}: ${match.text}`);
      }

      return lines.join("\n");
    },
    {
      name: "grep",
      description: customDescription || GREP_TOOL_DESCRIPTION,
      schema: z3.object({
        pattern: z3.string().describe("Regex pattern to search for"),
        path: z3
          .string()
          .optional()
          .default("/")
          .describe("Base path to search from (default: /)"),
        glob: z3
          .string()
          .optional()
          .nullable()
          .describe("Optional glob pattern to filter files (e.g., '*.py')"),
      }),
    },
  );
}

/**
 * Options for creating filesystem middleware.
 */
export interface FilesystemMiddlewareOptions {
  /** Backend instance or factory (default: StateBackend) */
  backend?: BackendProtocol | BackendFactory;
  /** Optional custom system prompt override */
  systemPrompt?: string | null;
  /** Optional custom tool descriptions override */
  customToolDescriptions?: Record<string, string> | null;
  /** Optional token limit before evicting a tool result to the filesystem (default: 20000 tokens, ~80KB) */
  toolTokenLimitBeforeEvict?: number | null;
}

/**
 * Create filesystem middleware with all tools and features.
 */
export function createFilesystemMiddleware(
  options: FilesystemMiddlewareOptions = {},
) {
  const {
    backend = (stateAndStore: StateAndStore) => new StateBackend(stateAndStore),
    systemPrompt: customSystemPrompt = null,
    customToolDescriptions = null,
    toolTokenLimitBeforeEvict = 20000,
  } = options;

  const systemPrompt = customSystemPrompt || FILESYSTEM_SYSTEM_PROMPT;

  const tools = [
    createLsTool(backend, {
      customDescription: customToolDescriptions?.ls,
    }),
    createReadFileTool(backend, {
      customDescription: customToolDescriptions?.read_file,
    }),
    createWriteFileTool(backend, {
      customDescription: customToolDescriptions?.write_file,
    }),
    createEditFileTool(backend, {
      customDescription: customToolDescriptions?.edit_file,
    }),
    createGlobTool(backend, {
      customDescription: customToolDescriptions?.glob,
    }),
    createGrepTool(backend, {
      customDescription: customToolDescriptions?.grep,
    }),
  ];

  // ===========================================================================
  // LangChain Middleware 생성
  // ===========================================================================
  return createMiddleware({
    name: "FilesystemMiddleware",
    // ---------------------------------------------------------------------------
    // 상태 스키마: 파일 데이터를 저장할 상태 필드 정의
    // ---------------------------------------------------------------------------
    // - files: Record<string, FileData> 타입의 상태 필드
    // - withLangGraph의 reducer를 사용하여 파일 추가/수정/삭제 처리
    // - fileDataReducer: 파일 업데이트 병합 및 null 값은 삭제로 처리
    stateSchema: FilesystemStateSchema as any,

    // ---------------------------------------------------------------------------
    // 6개 파일시스템 도구 등록
    // ---------------------------------------------------------------------------
    tools,

    // ---------------------------------------------------------------------------
    // wrapModelCall: 모델 호출 시 시스템 프롬프트에 파일시스템 안내 추가
    // ---------------------------------------------------------------------------
    // - 에이전트가 파일 도구 사용법을 알 수 있도록 프롬프트에 설명 추가
    // - 기존 시스템 프롬프트 + 파일시스템 안내 결합
    wrapModelCall: systemPrompt
      ? async (request, handler: any) => {
          const currentSystemPrompt = request.systemPrompt || "";
          const newSystemPrompt = currentSystemPrompt
            ? `${currentSystemPrompt}\n\n${systemPrompt}`
            : systemPrompt;
          return handler({ ...request, systemPrompt: newSystemPrompt });
        }
      : undefined,

    // ---------------------------------------------------------------------------
    // wrapToolCall: 도구 호출 후 대용량 결과 자동 Eviction
    // ---------------------------------------------------------------------------
    // - 도구 실행 결과가 toolTokenLimitBeforeEvict(기본 20K 토큰) 초과 시
    // - 결과를 파일로 저장하고 참조 메시지로 대체
    // - 이를 통해 컨텍스트 윈도우 오버플로우 방지
    wrapToolCall: toolTokenLimitBeforeEvict
      ? ((async (request: any, handler: any) => {
          // 도구 실행 (원본 handler 호출)
          const result = await handler(request);

          // -----------------------------------------------------------------------
          // processToolMessage: 개별 ToolMessage의 크기 체크 및 Eviction 처리
          // -----------------------------------------------------------------------
          // - 도구 결과 메시지가 토큰 제한을 초과하면 파일로 저장
          // - 원본 메시지는 파일 참조로 대체
          async function processToolMessage(msg: ToolMessage) {
            // 토큰 제한 체크: 문자열 길이 / 4 ≈ 토큰 수
            if (
              typeof msg.content === "string" &&
              msg.content.length > toolTokenLimitBeforeEvict! * 4
            ) {
              // Backend 인스턴스 가져오기 (StateAndStore 구성)
              const stateAndStore: StateAndStore = {
                state: request.state || {},
                store: request.config?.store,
              };
              const resolvedBackend = getBackend(backend, stateAndStore);

              // 도구 호출 ID를 파일명으로 사용 (경로 안전 처리)
              const sanitizedId = sanitizeToolCallId(
                request.toolCall?.id || msg.tool_call_id,
              );
              const evictPath = `/large_tool_results/${sanitizedId}`;

              // 대용량 결과를 파일로 저장
              const writeResult = await resolvedBackend.write(
                evictPath,
                msg.content,
              );

              if (writeResult.error) {
                return { message: msg, filesUpdate: null };
              }

              // 원본 메시지를 간단한 참조 메시지로 대체
              const truncatedMessage = new ToolMessage({
                content: `Tool result too large (${Math.round(msg.content.length / 4)} tokens). Content saved to ${evictPath}`,
                tool_call_id: msg.tool_call_id,
                name: msg.name,
              });

              return {
                message: truncatedMessage, // 축약된 메시지 반환
                filesUpdate: writeResult.filesUpdate, // 파일 업데이트 정보
              };
            }
            // 토큰 제한 이내인 경우 원본 메시지 그대로 반환
            return { message: msg, filesUpdate: null };
          }

          // -----------------------------------------------------------------------
          // 결과 타입에 따른 처리
          // -----------------------------------------------------------------------

          // Case 1: 단일 ToolMessage인 경우
          if (result instanceof ToolMessage) {
            const processed = await processToolMessage(result);

            // Eviction이 발생했으면 Command로 상태 업데이트
            // LangGraph는 Command를 통해 immutable하게 상태를 업데이트
            if (processed.filesUpdate) {
              return new Command({
                update: {
                  files: processed.filesUpdate, // 파일 상태 업데이트
                  messages: [processed.message], // 축약된 메시지 추가
                },
              });
            }

            // Eviction이 없으면 원본 메시지 그대로 반환
            return processed.message;
          }

          // Case 2: Command 객체인 경우 (write_file, edit_file 등이 반환)
          // Command 내부의 메시지들도 Eviction 체크 필요
          if (isCommand(result)) {
            const update = result.update as any;
            if (!update?.messages) {
              return result; // 메시지가 없으면 그대로 반환
            }

            let hasLargeResults = false;
            const accumulatedFiles: Record<string, FileData> = {
              ...(update.files || {}),
            };
            const processedMessages: ToolMessage[] = [];

            // Command 내 모든 메시지 처리
            for (const msg of update.messages) {
              if (msg instanceof ToolMessage) {
                const processed = await processToolMessage(msg);
                processedMessages.push(processed.message);

                if (processed.filesUpdate) {
                  hasLargeResults = true;
                  // 여러 파일 업데이트를 누적
                  Object.assign(accumulatedFiles, processed.filesUpdate);
                }
              } else {
                processedMessages.push(msg);
              }
            }

            // Eviction이 발생했으면 새 Command로 파일 업데이트 포함
            if (hasLargeResults) {
              return new Command({
                update: {
                  ...update,
                  messages: processedMessages,
                  files: accumulatedFiles, // 모든 파일 업데이트 통합
                },
              });
            }
          }

          // 그 외의 경우 원본 결과 그대로 반환
          return result;
        }) as any)
      : undefined,
  });
}
